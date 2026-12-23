import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from evals.synthetic_degrader import degrade
from photo_restore.cli import main
from photo_restore.core import detect, detect_outside_faces, find_faces, load_config, load_image, restore
from photo_restore.review import Review

SAMPLES = Path(__file__).parents[1] / "assets" / "sample_photos"


@pytest.fixture
def damaged():
    return degrade(load_image(SAMPLES / "grace_hopper.jpg")[0], seed=1)[0]


@pytest.fixture
def scan(tmp_path, damaged):
    path = tmp_path / "scans" / "a.png"
    path.parent.mkdir()
    cv2.imwrite(str(path), damaged)
    return path


def config(tmp_path, text):
    path = tmp_path / "custom.yaml"
    path.write_text(text)
    return str(path)


@pytest.mark.parametrize("tone, mode, other", [(250, "bright", "dark"), (5, "dark", "bright")])
def test_finds_scratch_and_dust_of_the_chosen_kind(tone, mode, other):
    img = np.full((200, 200, 3), 128, np.uint8)
    cv2.line(img, (20, 20), (180, 150), (tone,) * 3, 2)
    cv2.circle(img, (150, 40), 2, (tone,) * 3, -1)
    damage = np.any(img != 128, axis=2)
    assert detect(img, load_config() | {"mode": mode})[damage].all()
    assert not detect(img, load_config() | {"mode": other})[damage].any()


def test_fading_a_photo_hardly_changes_what_is_found(damaged):
    faded = np.rint(damaged * 0.25 + 90).astype(np.uint8)
    normal, faint = (detect(img, load_config()) > 0 for img in (damaged, faded))
    assert (normal & faint).sum() > 0.7 * (normal | faint).sum()


def test_faded_photo_without_damage_is_left_alone():
    noise = np.random.default_rng(0).normal(110, 1.5, (300, 300, 3))
    assert not detect(np.rint(noise).astype(np.uint8), load_config()).any()


@pytest.mark.parametrize("method", ["telea", "ns"])
@pytest.mark.parametrize("gray", [False, True])
def test_only_masked_pixels_change_and_runs_repeat_exactly(damaged, method, gray):
    img = cv2.cvtColor(damaged, cv2.COLOR_BGR2GRAY) if gray else damaged
    cfg = load_config() | {"method": method}
    mask = detect(img, cfg)
    out = restore(img, mask, cfg)
    assert np.array_equal(out[mask == 0], img[mask == 0])
    assert not np.array_equal(out, img)
    assert np.array_equal(out, restore(img, detect(img, cfg), cfg))


def test_cli_writes_results_and_leaves_the_source_alone(scan, tmp_path):
    before = hashlib.sha256(scan.read_bytes()).digest()
    out = tmp_path / "out"
    assert main([str(scan.parent), "--auto", "--out", str(out)]) == 0
    assert hashlib.sha256(scan.read_bytes()).digest() == before
    assert {p.name for p in out.iterdir()} == {
        "restored_a.png", "mask_a.png", "overlay_a.png", "comparison_a.png", "summary_a.json"}
    source, saved, mask = (cv2.imread(str(p)) for p in (scan, out / "restored_a.png", out / "mask_a.png"))
    assert np.array_equal(saved[mask == 0], source[mask == 0])
    assert json.loads((out / "summary_a.json").read_text())["status"] == "OK"


def test_review_is_the_default_and_skipping_saves_nothing(scan, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("photo_restore.review.review", lambda img, cfg: seen.append(img.shape))
    out = tmp_path / "out"
    assert main([str(scan), "--out", str(out)]) == 0
    assert len(seen) == 1 and not list(out.iterdir())


@pytest.mark.parametrize("turn", range(4))
def test_auto_leaves_the_face_alone_even_in_sideways_scans(tmp_path, turn):
    img = load_image(SAMPLES / "grace_hopper.jpg")[0].copy()
    cv2.line(img, (230, 240), (300, 260), (0, 0, 0), 2)  # across the face
    cv2.line(img, (20, 60), (60, 160), (0, 0, 0), 2)  # background
    img = np.rot90(img, turn).copy()
    path = tmp_path / "in" / "a.png"
    path.parent.mkdir()
    cv2.imwrite(str(path), img)
    assert detect(np.rot90(img, -turn).copy(), load_config())[230:270, 220:310].any()
    assert main([str(path), "--auto", "--out", str(tmp_path / "out")]) == 0
    out = np.rot90(cv2.imread(str(tmp_path / "out" / "restored_a.png")), -turn)
    before = np.rot90(img, -turn)
    assert np.array_equal(out[180:330, 200:330], before[180:330, 200:330])
    assert not np.array_equal(out[50:170, 10:70], before[50:170, 10:70])
    assert json.loads((tmp_path / "out" / "summary_a.json").read_text())["faces_protected"] >= 1


@pytest.mark.parametrize("name", ["china", "flower"])
def test_photos_without_faces_are_repaired_as_before(name):
    img = degrade(load_image(SAMPLES / f"{name}.jpg")[0], seed=1)[0]
    mask, faces = detect_outside_faces(img, load_config())
    assert faces == 0 and np.array_equal(mask, detect(img, load_config()))


def test_finds_faces_in_large_and_gray_photos():
    img = load_image(SAMPLES / "grace_hopper.jpg")[0]
    big = cv2.cvtColor(cv2.resize(img, None, fx=5, fy=5), cv2.COLOR_BGR2GRAY)
    faces, count = find_faces(big)
    assert count >= 1 and faces.shape == big.shape and faces[1250, 1300]


def test_earlier_results_are_kept_unless_overwrite(scan, tmp_path):
    out = tmp_path / "out"
    assert main([str(scan), "--auto", "--out", str(out)]) == 0
    (out / "restored_a.png").write_bytes(b"mine")
    assert main([str(scan), "--auto", "--out", str(out)]) == 1
    assert (out / "restored_a.png").read_bytes() == b"mine"
    assert main([str(scan), "--auto", "--out", str(out), "--overwrite"]) == 0
    assert (out / "restored_a.png").read_bytes() != b"mine"


def test_refuses_to_write_beside_the_originals(scan):
    with pytest.raises(SystemExit):
        main([str(scan), "--auto", "--out", str(scan.parent), "--overwrite"])


def test_oversized_mask_is_not_repaired(scan, tmp_path):
    out = tmp_path / "out"
    assert main([str(scan), "--auto", "--out", str(out), "--config", config(tmp_path, "max_mask_pct: 0.1")]) == 1
    assert json.loads((out / "summary_a.json").read_text())["status"] == "MASK_TOO_LARGE"
    assert not (out / "restored_a.png").exists()


def test_bad_files_are_reported_and_the_rest_still_run(scan, tmp_path, capsys):
    cv2.imwrite(str(scan.with_name("deep.tiff")), np.zeros((20, 20, 3), np.uint16))
    scan.with_name("broken.jpg").write_text("not a photo")
    assert main([str(scan.parent), "--auto", "--out", str(tmp_path / "out")]) == 1
    printed = capsys.readouterr().out
    assert "a.png: OK" in printed and "only 8-bit" in printed and "not a readable image" in printed


@pytest.mark.parametrize("text", ["treshold: 5", "threshold: 0", "threshold: high", "kernel_size: 8", "method: magic"])
def test_bad_config_is_rejected(tmp_path, text):
    with pytest.raises(ValueError):
        load_config(config(tmp_path, text))


def test_brush_edits_survive_slider_moves(damaged):
    state = Review(damaged, load_config())
    y, x = np.argwhere(state.auto > 0)[0]
    state.on_mouse(cv2.EVENT_RBUTTONDOWN, int(x), int(y), 0)
    assert state.mask[y, x] == 0
    state.on_mouse(cv2.EVENT_RBUTTONUP, int(x), int(y), 0)
    state.on_mouse(cv2.EVENT_LBUTTONDOWN, 300, 300, 0)
    state.set("threshold", 60)
    state.set("kernel_size", 10)
    assert state.cfg["kernel_size"] == 11
    assert state.mask[y, x] == 0 and state.mask[300, 300] == 255
    state.on_key("r")
    assert np.array_equal(state.mask, state.auto)


def test_brush_lands_under_the_cursor_when_zoomed(damaged):
    state = Review(damaged, load_config() | {"threshold": 255})
    state.on_mouse(cv2.EVENT_MOUSEMOVE, 200, 300, 0)
    state.on_key("+")
    state.on_key("+")
    x, y, _, _ = state.window()
    state.on_mouse(cv2.EVENT_LBUTTONDOWN, 40, 80, 0)
    assert state.mask[y + 20, x + 10] == 255


def test_review_protects_faces_until_the_user_paints_on_them():
    img = cv2.imread("assets/sample_photos/grace_hopper.jpg")
    cv2.line(img, (230, 240), (300, 260), (0, 0, 0), 2)  # across the face
    state = Review(img, load_config())
    face = state.faces > 0
    assert state.face_count >= 1 and detect(img, load_config())[face].any()
    assert not state.mask[face].any()
    state.set("threshold", 20)
    assert not state.mask[face].any() and state.mask[~face].any()
    state.edits[250, 265] = 1
    state.refresh()
    assert state.mask[250, 265] == 255
    state.on_key("r")
    assert not state.mask[face].any()


def test_e_key_turns_the_left_button_into_an_eraser():
    state = Review(np.full((100, 100, 3), 128, np.uint8), load_config())

    def drag():
        state.on_mouse(cv2.EVENT_LBUTTONDOWN, 20, 50, cv2.EVENT_FLAG_LBUTTON)
        state.on_mouse(cv2.EVENT_MOUSEMOVE, 80, 50, cv2.EVENT_FLAG_LBUTTON)
        state.on_mouse(cv2.EVENT_LBUTTONUP, 80, 50, 0)

    drag()
    assert state.mask[50, 20:80].all()
    state.on_key("e")
    drag()
    assert not state.mask.any()
    state.on_key("e")
    drag()
    assert state.mask[50, 20:80].all()
