from amvcharsplit.viewpipe import enforce_view, VIEWS

def L(name, bb=(0,0,10,10)): return {"name": name, "bbox": list(bb)}
LAYERS=[L("face"),L("iris-l"),L("iris-r", (0,0,20,20)),L("eyewhite-l"),
        L("eyewhite-r",(0,0,20,20)),L("eyebrow-l"),L("nose"),L("mouth"),
        L("back hair"),L("topwear"),L("ear-l"),L("ear-r",(0,0,20,20))]

def test_back_zero_face():
    kept, dropped, _ = enforce_view(LAYERS, "back")
    names={r["name"] for r in kept}
    assert not any(n.startswith(("iris","eyewhite","eyebrow")) or
                   n in ("nose","mouth") for n in names)
    assert "face" in names and "back hair" in names and dropped

def test_side_one_eye_stack_larger_wins():
    kept, dropped, warn = enforce_view(LAYERS, "side")
    names={r["name"] for r in kept}
    assert "iris-r" in names and "iris-l" not in names
    assert "ear-l" not in names and warn

def test_front_full_warns_incomplete():
    kept, dropped, warn = enforce_view(LAYERS, "front")
    assert len(kept)==len(LAYERS) and not dropped and not warn
    _,_,warn2 = enforce_view([L("iris-l")], "front")
    assert warn2

def test_bad_view():
    try:
        enforce_view(LAYERS, "top"); assert False
    except ValueError: pass
    assert VIEWS == ("front","side","back")
