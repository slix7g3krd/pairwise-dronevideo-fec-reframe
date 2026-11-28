# pairwise-dronevideo-fec-reframe

## 领域

游戏、图形与多媒体

## 主题

无人机图传前向纠错与帧重组

## 说明

分片序号扩展、FEC 完成门、关键帧请求。

初始状态下 `av/dronevideo.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
