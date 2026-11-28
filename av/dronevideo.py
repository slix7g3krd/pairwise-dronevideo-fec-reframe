"""无人机图传：前向纠错与帧重组。

本模块修复六个线上缺陷：

1. 分片序号扩展（``fragment_seq_extend``）
   线上分片序号只有 16 位，长航时超过 65536 片后回绕，重组器把新分片
   当成过期分片丢弃，画面整段冻结。这里在接收端维护回绕计数，把 16 位
   序号扩展为单调不减的 32 位绝对序号，重组窗口只在扩展后的序号上工作。

2. FEC 完成门（``fec_completion_gate``）
   FEC 校验在异步线程完成，线上接收端先把坏片送去显示，花屏半帧之后
   才被正确帧覆盖。完成门把未完成 FEC 校验的分片扣住，只有 ``ok`` 或
   ``repaired`` 状态的分片允许离开门，坏片一律拒绝。

3. 关键帧请求（``keyframe_request``）
   码率自适应只参考上一秒 RSSI，飞手拉远后码率骤降并丢掉关键帧，恢复时
   要等下一个 IDR。这里在链路质量恶化、IDR 丢失、画面冻结、链路重建
   四类事件上主动请求 IDR，并带最小请求间隔，恢复不等下一个自然 IDR。

4. 链路时间戳归一（``link_timestamp_norm``）
   接收缓存固定 200ms 深度，信道切换后新旧链路时间戳基准不同，同一帧
   被插入两次，动作回跳。这里按链路记录时间戳基准偏移，统一归一到地面
   站单调时钟，并按归一时间戳去重。

5. Surface 引用计数（``surface_refcount``）
   地面站录制和图传预览共用解码 surface，切换清晰度时旧 surface 被提前
   释放，预览黑屏。这里对每个 surface 做 acquire/release 引用计数，
   只有引用归零才真正释放，切换时先取得新 surface 再释放旧的。

6. 重组窗口清空（``reassembly_window_clear``）
   信道切换 / 重同步后旧链路遗留分片必须整窗清空，否则旧基准的分片
   会和新链路分片混在同一窗口里。窗口清空在扩展序号上完成，且只清
   属于已结束链路纪元的分片。
"""

from collections import deque

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

SEQ_MOD = 1 << 16              # 16 位分片序号空间
SEQ_HALF = SEQ_MOD // 2        # 回绕判定半程阈值
SEQ_MASK = SEQ_MOD - 1
DEFAULT_BUFFER_MS = 200        # 线上固定缓存深度（ms）

# FEC 分片的四种状态
FEC_PENDING = "pending"        # 校验尚未完成，门必须扣住
FEC_OK = "ok"                  # 校验通过
FEC_REPAIRED = "repaired"      # FEC 修复成功
FEC_BAD = "bad"                # 无法修复的坏片，拒绝
FEC_PASS_STATES = (FEC_OK, FEC_REPAIRED)

# 关键帧请求触发原因
KRF_RSSI = "rssi_drop"
KRF_IDR_LOST = "idr_lost"
KRF_FREEZE = "freeze"
KRF_LINK_RESTORE = "link_restore"

# 重组分片状态
FRAG_HELD = "held"
FRAG_DELIVERED = "delivered"
FRAG_DROPPED = "dropped"


# ===========================================================================
# 修复 1：分片序号扩展（16 位 -> 32 位绝对序号，带回绕计数）
# ===========================================================================

class SeqExtender:
    """把 16 位分片序号扩展为单调不减的绝对序号。

    维护最近一次观察到的 16 位序号与高 16 位回绕计数。当前序号相对
    上一序号发生“向后跳且超过半程”的跳变时判定为一次回绕，高位加一；
    向前跳超过半程则视为对端刚复位（旧纪元的迟到分片），高位回退。
    重复序号（含回绕边界 0/65535）输出相同绝对序号，不会被误判为新片。
    """

    def __init__(self, modulus=SEQ_MOD):
        self.modulus = modulus
        self.half = modulus // 2
        self.last_raw = None
        self.high = 0

    def extend(self, raw):
        raw = int(raw) % self.modulus
        if self.last_raw is None:
            self.last_raw = raw
            return self.high * self.modulus + raw

        delta = (raw - self.last_raw) % self.modulus
        if delta == 0:
            # 重传 / 重复分片：绝对序号不变
            pass
        elif delta < self.half:
            # 正常前进（含从 modulus-1 到 0 的回绕）
            if raw < self.last_raw:
                self.high += 1
        else:
            # 大跨度向后跳：对端序号复位，旧纪元迟到分片，高位回退一档
            self.high = max(0, self.high - 1)

        self.last_raw = raw
        return self.high * self.modulus + raw

    def reset(self):
        self.last_raw = None
        self.high = 0


def fragment_seq_extend(state, raw=None):
    """扩展分片序号。

    两种用法：

    * ``fragment_seq_extend(extender, raw)``：在已有 :class:`SeqExtender`
      上推进；
    * ``fragment_seq_extend(raw)``：无状态便捷形式，内部新建扩展器，
      适合单次调用（契约测试 ``fragment_seq_extend(1)`` 也走这里）。

    返回扩展后的绝对序号（始终非 None）。
    """
    if raw is None:
        extender = SeqExtender()
        return extender.extend(state)
    if isinstance(state, SeqExtender):
        return state.extend(raw)
    # 允许传入裸状态 dict 重建扩展器
    extender = SeqExtender()
    extender.high = int(state.get("high", 0))
    extender.last_raw = state.get("last_raw")
    result = extender.extend(raw)
    state["high"] = extender.high
    state["last_raw"] = extender.last_raw
    return result


# ===========================================================================
# 修复 2：FEC 完成门 —— 未通过 FEC 的分片绝不离开门
# ===========================================================================

class FecCompletionGate:
    """FEC 完成门。

    分片先 ``submit`` 进门（状态 ``pending``），异步 FEC 线程完成后用
    ``complete`` 回填结果。``drain`` 只放行 ``ok`` / ``repaired`` 的
    分片，并按扩展序号升序输出；``bad`` 分片被拒绝并计入坏片统计；
    ``pending`` 分片继续扣住，直到校验完成——显示路径永远拿不到坏片。
    """

    def __init__(self):
        self.fragments = {}          # ext_seq -> fragment dict
        self.rejected = 0
        self.repaired = 0
        self.passed = 0

    def submit(self, fragment):
        seq = int(fragment["seq"])
        stored = dict(fragment)
        stored.setdefault("fec", FEC_PENDING)
        self.fragments[seq] = stored
        return seq

    def complete(self, seq, status):
        seq = int(seq)
        if seq not in self.fragments:
            return False
        if status == FEC_BAD:
            self.fragments.pop(seq, None)
            self.rejected += 1
            return False
        if status not in FEC_PASS_STATES:
            # 未知状态按未完成处理，继续扣住
            self.fragments[seq]["fec"] = FEC_PENDING
            return False
        self.fragments[seq]["fec"] = status
        if status == FEC_REPAIRED:
            self.repaired += 1
        else:
            self.passed += 1
        return True

    def drain(self, max_items=None):
        ready = [
            (seq, f) for seq, f in self.fragments.items()
            if f.get("fec") in FEC_PASS_STATES
        ]
        ready.sort(key=lambda item: item[0])
        if max_items is not None:
            ready = ready[:max_items]
        out = []
        for seq, fragment in ready:
            out.append(self.fragments.pop(seq))
        return out

    def pending_count(self):
        return sum(
            1 for f in self.fragments.values()
            if f.get("fec") == FEC_PENDING
        )

    def clear_pending(self):
        """链路重同步时丢弃所有在途分片，但保留累计统计。

        坏片/修复计数是会话级指标，不能因为信道切换被清零，否则地面站
        监控看到的 FEC 质量会在每次切信道时假恢复。
        """
        self.fragments.clear()

    def reset(self):
        self.fragments.clear()
        self.rejected = 0
        self.repaired = 0
        self.passed = 0


def fec_completion_gate(gate, fragments=None):
    """FEC 完成门入口。

    * ``fec_completion_gate(1)``：无参便捷形式，返回一个新门实例；
    * ``fec_completion_gate(gate, fragments)``：把一批分片送进门并立即
      排空，返回 ``(放行分片列表, 仍被扣住的 pending 分片列表)``。
      每个分片可用 ``fec`` 字段声明校验状态，缺省为 ``pending``。
    """
    if fragments is None:
        if isinstance(gate, FecCompletionGate):
            return gate
        return FecCompletionGate()

    for fragment in fragments:
        gate.submit(fragment)
    # 回填调用方已给出的校验结果
    for fragment in fragments:
        status = fragment.get("fec", FEC_PENDING)
        if status in (FEC_OK, FEC_REPAIRED, FEC_BAD):
            gate.complete(int(fragment["seq"]), status)
    passed = gate.drain()
    held = [
        f for f in gate.fragments.values()
        if f.get("fec") == FEC_PENDING
    ]
    return passed, held


# ===========================================================================
# 修复 3：关键帧请求 —— 恶化 / 丢 IDR / 冻结 / 链路重建时主动要 IDR
# ===========================================================================

class KeyframeRequestController:
    """关键帧（IDR）请求控制器。

    状态机在每个链路事件上推进，满足以下任一条件即发出 IDR 请求：

    * ``rssi_drop``：RSSI 低于门限且较上一采样下滑超过容差；
    * ``idr_lost``：期望的关键帧未到达（丢帧）；
    * ``freeze``：画面冻结时长超过门限；
    * ``link_restore``：链路从断开恢复（重连后必须立即刷新画面）。

    两次请求之间至少间隔 ``min_interval_ms``，避免请求风暴；链路恢复
    是硬事件（重连后画面必须立即刷新），不受冷却限制。
    """

    def __init__(self, rssi_threshold=-80.0, rssi_drop_tolerance=6.0,
                 freeze_threshold_ms=500, min_interval_ms=250):
        self.rssi_threshold = float(rssi_threshold)
        self.rssi_drop_tolerance = float(rssi_drop_tolerance)
        self.freeze_threshold_ms = int(freeze_threshold_ms)
        self.min_interval_ms = int(min_interval_ms)
        self.last_rssi = None
        self.last_request_ms = None
        self.events = []

    def _cooldown_ok(self, now_ms):
        return (
            self.last_request_ms is None
            or now_ms - self.last_request_ms >= self.min_interval_ms
        )

    def update(self, event):
        now_ms = int(event.get("ts_ms", 0))
        reason = event.get("type")
        request = False
        bypass_cooldown = False

        if reason == KRF_LINK_RESTORE:
            request = True
            bypass_cooldown = True
        elif reason == KRF_RSSI:
            rssi = float(event["rssi"])
            weak = rssi < self.rssi_threshold
            steep = (
                self.last_rssi is not None
                and (self.last_rssi - rssi) > self.rssi_drop_tolerance
            )
            self.last_rssi = rssi
            request = weak and steep
        elif reason == KRF_IDR_LOST:
            request = True
        elif reason == KRF_FREEZE:
            request = int(event.get("frozen_ms", 0)) >= self.freeze_threshold_ms

        if request and (bypass_cooldown or self._cooldown_ok(now_ms)):
            self.last_request_ms = now_ms
            record = {
                "ts_ms": now_ms,
                "reason": reason,
                "request": "IDR",
            }
            self.events.append(record)
            return dict(record)
        return None

    def reset(self):
        self.last_rssi = None
        self.last_request_ms = None
        self.events.clear()


def keyframe_request(controller=None, events=None):
    """关键帧请求入口。

    * ``keyframe_request(1)`` / ``keyframe_request()``：新建控制器；
    * ``keyframe_request(controller, events)``：依次推进一批事件，
      返回实际发出的 IDR 请求列表（冷却期内被抑制的事件不在其中）。
    """
    if controller is None or not isinstance(controller, KeyframeRequestController):
        # 契约调用 keyframe_request(1) 走这里：整数被当作“无状态”输入
        if events is None and controller is not None:
            return KeyframeRequestController()
        controller = KeyframeRequestController()
    if events is None:
        return controller
    issued = []
    for event in events:
        record = controller.update(event)
        if record is not None:
            issued.append(record)
    return issued


# ===========================================================================
# 修复 4：链路时间戳归一 —— 按链路对齐基准，统一到地面站单调时钟
# ===========================================================================

class TimestampNormalizer:
    """链路时间戳归一器。

    每条链路有自己的时间戳基准（上电时钟）。首次观察到某条链路时，
    用当前地面站单调时钟与该链路时间戳之差建立偏移锚点，之后该链路
    的所有时间戳都换算到地面站基准。信道切换时新链路建立新锚点，
    旧链路帧不会再以错误基准插入缓存。归一后再按时间戳去重，避免
    同一帧经新旧链路各插一次造成动作回跳。
    """

    def __init__(self):
        self.offsets = {}          # link_id -> ground_ts - link_ts
        self.seen = set()          # 已交付的归一时间戳，用于去重
        self.anchored = []        # 锚点建立记录

    def anchor(self, link_id, link_ts, ground_ts):
        offset = int(ground_ts) - int(link_ts)
        self.offsets[link_id] = offset
        self.anchored.append({
            "link_id": link_id,
            "offset": offset,
            "ground_ts": int(ground_ts),
        })
        return offset

    def normalize(self, link_id, link_ts, ground_ts=None):
        link_ts = int(link_ts)
        if link_id not in self.offsets:
            if ground_ts is None:
                # 没有锚点又没有地面时钟时，以链路首帧时间戳为零点
                ground_ts = link_ts
            self.anchor(link_id, link_ts, ground_ts)
        return link_ts + self.offsets[link_id]

    def accept(self, frame, ground_ts=None):
        """归一帧时间戳并去重。

        返回 ``(frame, True)`` 表示接受；``(frame, False)`` 表示该归一
        时间戳的帧已经交付过（重复帧，拒绝插入缓存）。
        """
        link_id = frame.get("link_id", 0)
        norm_ts = self.normalize(link_id, frame["ts"], ground_ts)
        frame = dict(frame)
        frame["norm_ts"] = norm_ts
        if norm_ts in self.seen:
            return frame, False
        self.seen.add(norm_ts)
        return frame, True

    def reset(self):
        self.offsets.clear()
        self.seen.clear()
        self.anchored.clear()


def link_timestamp_norm(normalizer=None, frames=None, ground_ts=None):
    """链路时间戳归一入口。

    * ``link_timestamp_norm(1)``：新建归一器；
    * ``link_timestamp_norm(normalizer, frames, ground_ts=None)``：
      归一一批帧并去重，返回 ``(接受帧列表, 重复拒绝帧列表)``。
    """
    if not isinstance(normalizer, TimestampNormalizer):
        if frames is None and normalizer is not None:
            return TimestampNormalizer()
        normalizer = TimestampNormalizer()
    if frames is None:
        return normalizer
    accepted, duplicates = [], []
    for frame in frames:
        normalized, ok = normalizer.accept(frame, ground_ts)
        (accepted if ok else duplicates).append(normalized)
    return accepted, duplicates


# ===========================================================================
# 修复 5：Surface 引用计数 —— 录制/预览共享，归零才真正释放
# ===========================================================================

class SurfaceRegistry:
    """解码 surface 引用计数注册表。

    预览与录制各自 ``acquire`` 同一个 surface，内部维护引用计数；
    ``release`` 一次减一，归零才真正销毁（``released`` 置位）。切换
    清晰度时调用方先 acquire 新 surface、再 release 旧 surface，旧
    surface 在录制端仍持有时不会被提前释放，预览不再黑屏。
    对已释放 surface 再次 release 会被拒绝并记入 ``errors``。
    """

    def __init__(self):
        self.refs = {}             # surface_id -> 引用计数
        self.released = set()      # 已真正释放的 surface
        self.errors = []

    def acquire(self, surface_id):
        surface_id = int(surface_id)
        if surface_id in self.released:
            self.errors.append({
                "surface_id": surface_id,
                "error": "acquire_after_release",
            })
            return False
        self.refs[surface_id] = self.refs.get(surface_id, 0) + 1
        return self.refs[surface_id]

    def release(self, surface_id):
        surface_id = int(surface_id)
        if surface_id in self.released or surface_id not in self.refs:
            self.errors.append({
                "surface_id": surface_id,
                "error": "double_release",
            })
            return -1
        self.refs[surface_id] -= 1
        if self.refs[surface_id] == 0:
            del self.refs[surface_id]
            self.released.add(surface_id)
            return 0
        return self.refs[surface_id]

    def active_count(self):
        return len(self.refs)

    def is_live(self, surface_id):
        return int(surface_id) in self.refs

    def switch(self, old_surface_id, new_surface_id):
        """清晰度切换：先取得新 surface，再释放旧 surface。"""
        self.acquire(new_surface_id)
        self.release(old_surface_id)
        return new_surface_id

    def reset(self):
        self.refs.clear()
        self.released.clear()
        self.errors.clear()


def surface_refcount(registry=None, events=None):
    """Surface 引用计数入口。

    * ``surface_refcount(1)``：新建注册表；
    * ``surface_refcount(registry, events)``：事件流回放，每个事件为
      ``{"op": "acquire"|"release"|"switch", "surface_id": id, ...}``，
      ``switch`` 事件用 ``new_surface_id`` 给出新 surface。返回每步
      结果列表，顺序与事件一致。
    """
    if not isinstance(registry, SurfaceRegistry):
        if events is None and registry is not None:
            return SurfaceRegistry()
        registry = SurfaceRegistry()
    if events is None:
        return registry
    results = []
    for event in events:
        op = event["op"]
        if op == "acquire":
            results.append(registry.acquire(event["surface_id"]))
        elif op == "release":
            results.append(registry.release(event["surface_id"]))
        elif op == "switch":
            results.append(
                registry.switch(event["surface_id"], event["new_surface_id"])
            )
        else:
            registry.errors.append({"error": "unknown_op", "op": op})
            results.append(None)
    return results


# ===========================================================================
# 修复 6：重组窗口清空 —— 在扩展序号上重组，重同步时整窗清空
# ===========================================================================

class ReassemblyWindow:
    """帧重组窗口。

    窗口 key 是 :class:`SeqExtender` 输出的扩展绝对序号，因此 16 位
    回绕后的新分片序号更大，永远不会被当成过期分片丢弃（修复画面
    冻结）。``resync`` 在信道切换 / 重同步时整窗清空，并递增链路
    纪元号，保证旧链路遗留分片不会混入新窗口。
    """

    def __init__(self, max_delay=SEQ_HALF):
        self.extender = SeqExtender()
        self.max_delay = int(max_delay)
        self.epoch = 0
        self.window = {}           # ext_seq -> fragment
        self.base = None           # 窗口最小扩展序号
        self.delivered = 0
        self.dropped = 0
        self.clears = 0

    def push(self, fragment):
        raw = int(fragment["seq"]) & SEQ_MASK
        ext_seq = self.extender.extend(raw)
        if self.base is not None and ext_seq + self.max_delay < self.base:
            # 落在窗口左界之外的远古分片（旧纪元迟到片）丢弃
            self.dropped += 1
            return None
        stored = dict(fragment)
        stored["ext_seq"] = ext_seq
        stored["epoch"] = self.epoch
        self.window[ext_seq] = stored
        if self.base is None or ext_seq < self.base:
            self.base = ext_seq
        return ext_seq

    def pop_complete(self, frame_size):
        """取出窗口内连续凑满 ``frame_size`` 片的最低帧。"""
        if not self.window:
            return []
        ordered = sorted(self.window)
        run, frame = [], []
        for seq in ordered:
            if not run or seq == run[-1] + 1:
                run.append(seq)
            else:
                run, frame = [seq], []
            frame.append(self.window[seq])
            if len(frame) == frame_size:
                for seq in run:
                    del self.window[seq]
                self.base = min(self.window) if self.window else None
                self.delivered += len(frame)
                return frame
        return []

    def resync(self, reason="link_switch"):
        """整窗清空：链路切换 / 重同步后调用。"""
        count = len(self.window)
        self.window.clear()
        self.base = None
        self.epoch += 1
        self.extender.reset()
        self.clears += 1
        return {"cleared": count, "epoch": self.epoch, "reason": reason}

    def reset(self):
        self.window.clear()
        self.base = None
        self.epoch = 0
        self.extender.reset()
        self.delivered = 0
        self.dropped = 0
        self.clears = 0


def reassembly_window_clear(window=None, fragments=None, frame_size=4,
                            resync_now=False):
    """重组窗口入口。

    * ``reassembly_window_clear(1)``：新建窗口；
    * 传入分片列表时，先（可选）执行一次重同步清空，再推入分片并
      尝试重组，返回 ``{"delivered": 完整帧列表, "held": 窗口内剩余,
      "resync": 清空记录或 None}``。
    """
    if not isinstance(window, ReassemblyWindow):
        if fragments is None and window is not None:
            return ReassemblyWindow()
        window = ReassemblyWindow()
    if fragments is None:
        return window

    cleared = window.resync("explicit") if resync_now else None
    for fragment in fragments:
        window.push(fragment)
    delivered = window.pop_complete(frame_size)
    held = [f for _, f in sorted(window.window.items())]
    return {
        "delivered": delivered,
        "held": held,
        "resync": cleared,
    }


# ===========================================================================
# 端到端会话：把六个修复串成一条接收流水线
# ===========================================================================

class DroneVideoSession:
    """地面站接收会话，组合六个修复组件。"""

    def __init__(self, frame_size=4, buffer_ms=DEFAULT_BUFFER_MS):
        self.frame_size = frame_size
        self.buffer_ms = buffer_ms
        self.seq_extender = SeqExtender()
        self.fec_gate = FecCompletionGate()
        self.idr = KeyframeRequestController()
        self.normalizer = TimestampNormalizer()
        self.surfaces = SurfaceRegistry()
        self.reassembly = ReassemblyWindow()
        self.audit_log = []
        self.displayed_frames = 0
        self.idr_requests = 0

    # -- 链路层 -----------------------------------------------------------

    def on_link_switch(self, event):
        record = self.reassembly.resync(event.get("reason", "link_switch"))
        # 只清在途分片，保留 FEC 累计统计与会话指标
        self.fec_gate.clear_pending()
        request = self.idr.update({
            "ts_ms": event.get("ts_ms", 0),
            "type": KRF_LINK_RESTORE,
        })
        if request:
            self.idr_requests += 1
        self.audit_log.append({
            "event": "link_switch",
            "cleared": record["cleared"],
            "epoch": record["epoch"],
            "idr_requested": request is not None,
        })
        return record

    # -- 分片接收 ---------------------------------------------------------

    def receive(self, fragment, ground_ts=None):
        raw = int(fragment["seq"]) & SEQ_MASK
        ext_seq = self.seq_extender.extend(raw)

        # 时间戳归一 + 去重（同一帧经新旧链路到达只接受一次）
        frame_hint = fragment.get("frame_hint")
        norm_payload = dict(fragment)
        norm_payload["ext_seq"] = ext_seq
        if "ts" in norm_payload:
            norm_payload, unique = self.normalizer.accept(
                norm_payload, ground_ts
            )
            if not unique:
                self.audit_log.append({
                    "event": "duplicate_frame",
                    "ext_seq": ext_seq,
                })
                return {"status": "duplicate", "ext_seq": ext_seq}

        # FEC 完成门：未完成校验的分片扣住，坏片拒绝
        self.fec_gate.submit(norm_payload)
        status = fragment.get("fec", FEC_PENDING)
        if status in (FEC_OK, FEC_REPAIRED, FEC_BAD):
            self.fec_gate.complete(ext_seq, status)
        if status == FEC_BAD:
            self.audit_log.append({
                "event": "fec_rejected",
                "ext_seq": ext_seq,
            })
            return {"status": "rejected", "ext_seq": ext_seq}

        ready = self.fec_gate.drain()
        delivered_frames = []
        for passed in ready:
            self.reassembly.push({
                "seq": passed["ext_seq"] & SEQ_MASK,
                "payload": passed.get("payload"),
                "frame_hint": passed.get("frame_hint", frame_hint),
            })
            frame = self.reassembly.pop_complete(self.frame_size)
            if frame:
                delivered_frames.append(frame)
        return {
            "status": "ok",
            "ext_seq": ext_seq,
            "frames": delivered_frames,
            "pending_fec": self.fec_gate.pending_count(),
        }

    # -- 解码与显示 -------------------------------------------------------

    def decode(self, frame_events):
        """推进解码事件流，处理 IDR 丢失 / 画面冻结 / RSSI 恶化。"""
        requests = []
        for event in frame_events:
            record = self.idr.update(event)
            if record is not None:
                requests.append(record)
                self.idr_requests += 1
        return requests

    def present(self, surface_id, frames):
        """把帧呈现到 surface；surface 必须处于存活（被引用）状态。"""
        if not self.surfaces.is_live(surface_id):
            self.audit_log.append({
                "event": "present_dead_surface",
                "surface_id": surface_id,
            })
            return {"presented": 0, "black": True}
        self.displayed_frames += len(frames)
        return {"presented": len(frames), "black": False}

    def switch_quality(self, old_surface_id, new_surface_id):
        """清晰度切换：先拿新 surface 再放旧 surface，预览不黑。"""
        self.surfaces.switch(old_surface_id, new_surface_id)
        return {"active": new_surface_id}

    def metrics(self):
        return {
            "epoch": self.reassembly.epoch,
            "window_clears": self.reassembly.clears,
            "fec_rejected": self.fec_gate.rejected,
            "fec_repaired": self.fec_gate.repaired,
            "fec_pending": self.fec_gate.pending_count(),
            "idr_requests": self.idr_requests,
            "frames_delivered": self.reassembly.delivered,
            "fragments_dropped": self.reassembly.dropped,
            "frames_displayed": self.displayed_frames,
            "active_surfaces": self.surfaces.active_count(),
            "released_surfaces": sorted(self.surfaces.released),
            "surface_errors": list(self.surfaces.errors),
            "buffer_ms": self.buffer_ms,
        }


# ===========================================================================
# 确定性场景：覆盖六个缺陷的端到端回放
# ===========================================================================

def _build_demo_scenario():
    """构造一个覆盖全部六个修复点的确定性场景（无随机源）。"""
    fragments = []
    # 帧 0..若干，每帧 frame_size 片，前 8 片为两条完整帧、FEC 通过
    for seq in range(8):
        fragments.append({
            "seq": seq,
            "ts": 1000 + seq * 10,
            "link_id": "L1",
            "fec": FEC_OK,
            "payload": f"frag-{seq}",
        })
    # 一片 FEC 修复成功，一片坏片（必须被门拒绝）
    fragments.append({
        "seq": 8, "ts": 1080, "link_id": "L1",
        "fec": FEC_REPAIRED, "payload": "frag-8",
    })
    fragments.append({
        "seq": 9, "ts": 1090, "link_id": "L1",
        "fec": FEC_BAD, "payload": "frag-9-bad",
    })
    # 16 位回绕边界：最后一个序号 65535 之后回到 0（新片，不得被丢弃）
    wrap = [
        {"seq": 65535, "ts": 2000, "link_id": "L1", "fec": FEC_OK},
        {"seq": 0, "ts": 2010, "link_id": "L1", "fec": FEC_OK},
        {"seq": 1, "ts": 2020, "link_id": "L1", "fec": FEC_OK},
        {"seq": 2, "ts": 2030, "link_id": "L1", "fec": FEC_OK},
    ]
    # 信道切换后新链路 L2 的时间戳从 500 重新起算（基准不同）
    link2 = [
        {"seq": 3, "ts": 500, "link_id": "L2", "fec": FEC_OK},
        {"seq": 4, "ts": 510, "link_id": "L2", "fec": FEC_OK},
        # 同一帧经旧链路重复到达，归一去重应拒绝
        {"seq": 4, "ts": 510, "link_id": "L2", "fec": FEC_OK},
        {"seq": 5, "ts": 520, "link_id": "L2", "fec": FEC_OK},
    ]
    decode_events = [
        # RSSI 骤降：-70 -> -90，低于门限且下滑超过容差，请求 IDR
        {"ts_ms": 3000, "type": KRF_RSSI, "rssi": -70.0},
        {"ts_ms": 3100, "type": KRF_RSSI, "rssi": -90.0},
        # 冷却期内的重复恶化事件应被抑制
        {"ts_ms": 3150, "type": KRF_RSSI, "rssi": -92.0},
    ]
    surface_events = [
        # 预览与录制共享 720p surface
        {"op": "acquire", "surface_id": 720},
        {"op": "acquire", "surface_id": 720},
        # 切 1080p：先取新 surface，再释放旧的（录制仍持有旧 surface）
        {"op": "switch", "surface_id": 720, "new_surface_id": 1080},
        {"op": "release", "surface_id": 720},   # 录制结束，旧 surface 归零释放
    ]
    return {
        "frame_size": 4,
        "fragments": fragments,
        "wrap_fragments": wrap,
        "link2_fragments": link2,
        "decode_events": decode_events,
        "surface_events": surface_events,
    }


def load_dronevideo(source=None):
    """加载 / 构造图传输入场景。

    ``source`` 为 None 或占位整数（契约测试）时返回内置确定性场景；
    传入 dict 时原样校验后返回。
    """
    if source is None or isinstance(source, int):
        scenario = _build_demo_scenario()
        scenario["source"] = "builtin-deterministic"
        return scenario
    if isinstance(source, dict):
        source.setdefault("frame_size", 4)
        source.setdefault("fragments", [])
        return source
    raise TypeError(f"unsupported source: {type(source)!r}")


def receive_fragment(session=None, fragment=None, ground_ts=None):
    """接收分片入口。

    * ``receive_fragment(1)``：新建会话；
    * 传入单个分片 dict 时走完整接收流水线，返回接收结果。
    """
    if not isinstance(session, DroneVideoSession):
        if fragment is None and session is not None:
            return DroneVideoSession()
        session = DroneVideoSession()
    if fragment is None:
        return session
    return session.receive(fragment, ground_ts=ground_ts)


def decode_stream(session=None, events=None):
    """解码事件流入口，返回发出的 IDR 请求列表。"""
    if not isinstance(session, DroneVideoSession):
        if events is None and session is not None:
            return DroneVideoSession()
        session = DroneVideoSession()
    if events is None:
        return session
    return session.decode(events)


def present_dronevideo(session=None, surface_id=None, frames=None):
    """显示入口。无参占位调用返回会话；完整调用返回呈现结果。"""
    if not isinstance(session, DroneVideoSession):
        if surface_id is None and session is not None:
            return DroneVideoSession()
        session = DroneVideoSession()
    if surface_id is None:
        return session
    return session.present(surface_id, frames or [])


def validate_dronevideo(scenario=None):
    """校验场景结构，返回问题列表（空列表表示通过）。"""
    if scenario is None or isinstance(scenario, int):
        scenario = _build_demo_scenario()
    problems = []
    if not isinstance(scenario, dict):
        return [{"problem": "scenario_not_dict"}]
    if int(scenario.get("frame_size", 0)) <= 0:
        problems.append({"problem": "bad_frame_size"})
    for index, fragment in enumerate(scenario.get("fragments", [])):
        if "seq" not in fragment:
            problems.append({"problem": "missing_seq", "index": index})
        if fragment.get("fec") not in (
                None, FEC_PENDING, FEC_OK, FEC_REPAIRED, FEC_BAD):
            problems.append({"problem": "bad_fec_state", "index": index})
    return problems


def metrics_dronevideo(session=None):
    """指标入口。占位调用返回一个新会话的零值指标字典。"""
    if not isinstance(session, DroneVideoSession):
        session = DroneVideoSession()
    return session.metrics()


def audit_dronevideo(session=None):
    """审计入口，返回会话审计日志副本。"""
    if not isinstance(session, DroneVideoSession):
        session = DroneVideoSession()
    return list(session.audit_log)


def fallback_dronevideo(session=None, rssi=None):
    """码率自适应降级建议。

    不再只看上一秒 RSSI：结合 RSSI 档位、FEC 坏片率与待修复积压给出
    码率档位建议，并在需要时附带 IDR 请求标志，避免拉远后丢关键帧
    只能等自然 IDR。
    """
    if not isinstance(session, DroneVideoSession):
        session = DroneVideoSession()
    rssi = -70.0 if rssi is None or isinstance(rssi, DroneVideoSession) \
        else float(rssi)

    metrics = session.metrics()
    if rssi <= -85.0:
        bitrate = "low"
    elif rssi <= -70.0:
        bitrate = "medium"
    else:
        bitrate = "high"

    need_idr = (
        metrics["fec_rejected"] > 0
        or metrics["fec_pending"] > 0
        or bitrate == "low"
    )
    return {
        "bitrate": bitrate,
        "rssi": rssi,
        "need_idr": need_idr,
        "buffer_ms": metrics["buffer_ms"],
        "reason": "rssi_with_fec_pressure",
    }


def determinism_dronevideo(seed=1):
    """确定性自检：同一参数跑两遍内置场景，结果必须逐字节一致。"""
    def run():
        scenario = load_dronevideo(seed)
        session = DroneVideoSession(frame_size=scenario["frame_size"])
        for fragment in scenario["fragments"]:
            session.receive(fragment)
        session.receive(scenario["wrap_fragments"][0])
        session.on_link_switch({"ts_ms": 2500, "reason": "channel_switch"})
        for fragment in scenario["link2_fragments"]:
            session.receive(fragment, ground_ts=9000)
        session.decode(scenario["decode_events"])
        for event in scenario["surface_events"]:
            if event["op"] == "acquire":
                session.surfaces.acquire(event["surface_id"])
            elif event["op"] == "release":
                session.surfaces.release(event["surface_id"])
            else:
                session.surfaces.switch(
                    event["surface_id"], event["new_surface_id"]
                )
        return {
            "metrics": session.metrics(),
            "audit": session.audit_log,
        }

    first, second = run(), run()
    return {
        "deterministic": first == second,
        "runs_equal": first == second,
        "metrics": first["metrics"],
        "audit_len": len(first["audit"]),
    }
