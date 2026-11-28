import pytest
import av.dronevideo as mod

CASES = [
    ("fragment_seq_extend", (1,)),
    ("fec_completion_gate", (1,)),
    ("keyframe_request", (1,)),
    ("link_timestamp_norm", (1,)),
    ("surface_refcount", (1,)),
    ("reassembly_window_clear", (1,)),
    ("load_dronevideo", (1,)),
    ("receive_fragment", (1,)),
    ("decode_stream", (1,)),
    ("present_dronevideo", (1,)),
    ("validate_dronevideo", (1,)),
    ("metrics_dronevideo", (1,)),
    ("audit_dronevideo", (1,)),
    ("fallback_dronevideo", (1,)),
    ("determinism_dronevideo", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
