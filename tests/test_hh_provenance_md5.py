"""Model-identity provenance for saved H-H runs.

A side is recorded by PATH, and a promotion overwrites the file in place,
so identical side strings can name different models. save_head_to_head
records each side's md5 and combine_head_to_head refuses to pool
mismatched ones.
"""

import os

import numpy as np
import pytest

from play_models import (
    combine_head_to_head, save_head_to_head, side_model_md5,
)


def _write_model(path, payload: bytes):
    path.write_bytes(payload)
    return str(path)


def _save(out_dir, model_path, per_game, side2="gnubg-ext"):
    return save_head_to_head(
        str(out_dir), per_game, game_mode="cubeful-money",
        side1=model_path, side2=side2, n_games=len(per_game),
    )


class TestSideModelMd5:
    def test_plain_path(self, tmp_path):
        p = _write_model(tmp_path / "m.pt", b"weights-A")
        import hashlib
        assert side_model_md5(p) == hashlib.md5(b"weights-A").hexdigest()

    def test_prefixed_spec_resolves_to_path(self, tmp_path):
        p = _write_model(tmp_path / "m.pt", b"weights-A")
        assert side_model_md5(f"kind:{p}") == side_model_md5(p)

    def test_hh_shim_md5_recorded_with_hedgehog_side(self, tmp_path, monkeypatch):
        shim = _write_model(tmp_path / "libhhagent.so", b"shim-bytes")
        monkeypatch.setenv("HH_LIB", shim)
        f = _save(tmp_path / "a", "m.pt", [1.0, -1.0], side2="hedgehog:x.ogxf")
        assert str(np.load(f)["hh_shim_md5"]) == side_model_md5(shim)
        f = _save(tmp_path / "b", "m.pt", [1.0, -1.0])
        assert "hh_shim_md5" not in np.load(f).files

    def test_engine_keywords_and_missing_are_empty(self, tmp_path):
        assert side_model_md5("gnubg-ext") == ""
        assert side_model_md5("opensage") == ""
        assert side_model_md5(str(tmp_path / "nope.pt")) == ""
        assert side_model_md5(None) == ""


class TestCombineMd5Guard:
    def test_md5_recorded_in_npz(self, tmp_path):
        model = _write_model(tmp_path / "m.pt", b"weights-A")
        f = _save(tmp_path / "runs", model, [1.0, -1.0, 2.0])
        d = np.load(f, allow_pickle=False)
        assert str(d["side1_md5"]) == side_model_md5(model)
        assert str(d["side2_md5"]) == ""  # engine side

    def test_same_model_pools(self, tmp_path):
        model = _write_model(tmp_path / "m.pt", b"weights-A")
        out = tmp_path / "runs"
        _save(out, model, [1.0, -1.0, 2.0, 1.0])
        _save(out, model, [-1.0, 1.0, -2.0, 1.0])
        res = combine_head_to_head(str(out), n_bootstrap=50, do_print=False)
        assert res is not None

    def test_promotion_in_place_is_refused(self, tmp_path):
        """Same path, different contents (a promotion) must not pool."""
        model = tmp_path / "prod.pt"
        out = tmp_path / "runs"
        _write_model(model, b"weights-OLD")
        _save(out, str(model), [1.0, -1.0, 2.0, 1.0])
        _write_model(model, b"weights-NEW")      # promotion overwrites
        _save(out, str(model), [-1.0, 1.0, -2.0, 3.0])
        with pytest.raises(ValueError, match="mixed side1 MODELS"):
            combine_head_to_head(str(out), n_bootstrap=50, do_print=False)

    def test_legacy_runs_without_md5_still_pool(self, tmp_path):
        """npz written before md5s existed have no field. They must not
        break pooling (they simply can't be distinguished)."""
        model = _write_model(tmp_path / "m.pt", b"weights-A")
        out = tmp_path / "runs"
        out.mkdir()
        f_new = _save(out, model, [1.0, -1.0, 2.0, 1.0])
        d = dict(np.load(f_new, allow_pickle=False))
        d.pop("side1_md5")
        d.pop("side2_md5")
        d["per_game"] = np.array([-1.0, 1.0, -2.0, 2.0])
        np.savez(str(out / "legacy.npz"), **d)
        res = combine_head_to_head(str(out), n_bootstrap=50, do_print=False)
        assert res is not None


class TestCombineSettingsGuard:
    """Play settings outside the side strings: Jacoby, bf16."""

    _n = 0

    def _save(self, out, side1, **kw):
        TestCombineSettingsGuard._n += 1        # distinct game streams
        return save_head_to_head(
            str(out), [1.0, -1.0, 2.0, float(self._n)],
            game_mode="cubeful-money",
            side1=side1, side2="x.pt", n_games=4, **kw)

    def test_sage_version_and_unpruned_refuse_to_pool(self, tmp_path, monkeypatch):
        """A run without sage_version (an older bgsage) does not pool with
        one that has it."""
        import play_models
        monkeypatch.setattr(play_models, "_sage_version", lambda *s: "9.9")
        monkeypatch.delenv("SAGE_UNPRUNED", raising=False)
        out = tmp_path / "runs"
        f = _save(out, "m.pt", [1.0, -1.0, 2.0, 1.0], side2="opensage")
        assert str(np.load(f)["sage_version"]) == "9.9"
        old = dict(np.load(f))
        del old["sage_version"]
        np.savez(out / "hh_old.npz", **{**old, "per_game": np.array([1.0, 3.0])})
        with pytest.raises(ValueError, match="sage_version"):
            combine_head_to_head(str(out), n_bootstrap=50, do_print=False)
        out2 = tmp_path / "runs2"
        _save(out2, "m.pt", [1.0, -1.0, 2.0, 1.0], side2="opensage")
        monkeypatch.setenv("SAGE_UNPRUNED", "1")
        _save(out2, "m.pt", [1.0, 1.0, 2.0, 1.0], side2="opensage")
        with pytest.raises(ValueError, match="sage_unpruned"):
            combine_head_to_head(str(out2), n_bootstrap=50, do_print=False)

    def test_sage_path_refuses_to_pool(self, tmp_path, monkeypatch):
        """Cubeless-money opensage runs record sage_path=analyzer; an
        absent field is a best_move_index run and refuses to pool."""
        import play_models
        monkeypatch.setattr(play_models, "_sage_version", lambda *s: "9.9")
        monkeypatch.delenv("SAGE_UNPRUNED", raising=False)
        out = tmp_path / "runs"
        f = save_head_to_head(str(out), [1.0, -1.0, 2.0, 1.0],
                              game_mode="cubeless-money", side1="m.pt",
                              side2="opensage", n_games=4)
        assert str(np.load(f)["sage_path"]) == "analyzer"
        combine_head_to_head(str(out), n_bootstrap=50, do_print=False)
        old = dict(np.load(f))
        del old["sage_path"]
        np.savez(out / "hh_old.npz", **{**old, "per_game": np.array([1.0, 3.0])})
        with pytest.raises(ValueError, match="sage_path"):
            combine_head_to_head(str(out), n_bootstrap=50, do_print=False)
        f = _save(tmp_path / "cf", "m.pt", [1.0], side2="opensage-native")
        assert "sage_path" not in np.load(f)

    def test_jacoby_refuses_to_pool(self, tmp_path):
        out = tmp_path / "runs"
        self._save(out, "m.pt", jacoby=True)
        self._save(out, "m.pt", jacoby=False)
        with pytest.raises(ValueError, match="jacoby"):
            combine_head_to_head(str(out), n_bootstrap=50, do_print=False)

    def test_c_api_and_backend_refuse_to_pool(self, tmp_path):
        """c_api and c_api_backend are identity; an absent c_api reads "0";
        c_api_describe (host ISA) is not identity."""
        c = lambda be, isa: {"c_api": "1", "c_api_backend": be,
                             "c_api_describe": f"simd {isa}"}
        out = tmp_path / "a"
        self._save(out, "m.pt", c_api_prov=c("simd", "avx2"))
        self._save(out, "m.pt", c_api_prov=c("simd", "avx512"))
        assert combine_head_to_head(str(out), n_bootstrap=50,
                                    do_print=False)["total_games"] == 8
        self._save(out, "m.pt", c_api_prov=c("torch", ""))
        with pytest.raises(ValueError, match="c_api_backend"):
            combine_head_to_head(str(out), n_bootstrap=50, do_print=False)
        out = tmp_path / "b"
        f = self._save(out, "m.pt", c_api_prov={"c_api": "0"})
        old = dict(np.load(f))
        del old["c_api"]
        np.savez(out / "hh_old.npz", **{**old, "per_game": np.array([1.0, 5.0])})
        assert combine_head_to_head(str(out), n_bootstrap=50,
                                    do_print=False)["total_games"] == 6
        self._save(out, "m.pt", c_api_prov=c("simd", "avx2"))
        with pytest.raises(ValueError, match="c_api"):
            combine_head_to_head(str(out), n_bootstrap=50, do_print=False)

    def test_same_settings_pool(self, tmp_path):
        out = tmp_path / "runs"
        self._save(out, "m.pt", jacoby=True)
        self._save(out, "m.pt", jacoby=True)
        r = combine_head_to_head(str(out), n_bootstrap=50, do_print=False)
        assert r["total_games"] == 8


class TestCliSaveRecordsSettings:
    """play_models --save-hh records jacoby / bf16 / depth like
    run_head_to_head, so CLI runs obey the pooling guard."""

    @staticmethod
    def _run(tmp_path, model, jacoby_flag):
        import os
        import subprocess
        import sys
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        r = subprocess.run(
            [sys.executable, os.path.join(repo, "play_models.py"),
             "--model1", model, "--model2", "random",
             "--game-mode", "cubeful-money", "--games", "2", jacoby_flag,
             "--save-hh", str(tmp_path / "runs")],
            capture_output=True, text=True, cwd=repo, timeout=600,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        assert r.returncode == 0, r.stderr[-3000:]

    def test_jacoby_recorded_and_guarded(self, tmp_path):
        import glob
        from model import TDNetwork
        model = str(tmp_path / "c.pt")
        TDNetwork(hidden_sizes=[8], encoder_name="cubeful_perspective196",
                  output_mode="equity").save(model)
        self._run(tmp_path, model, "--jacoby")
        (f,) = glob.glob(str(tmp_path / "runs" / "*.npz"))
        d = np.load(f)
        assert str(d["jacoby"]) == "True" and str(d["bf16"]) == "False"
        assert str(d["side1_depth"]) == "0ply"
        # The --no-jacoby run's npz, written as the CLI writes it.
        from play_models import save_head_to_head
        save_head_to_head(
            str(tmp_path / "runs"), d["per_game"], game_mode=str(d["game_mode"]),
            side1=str(d["side1"]), side2=str(d["side2"]), n_games=int(d["n_games"]),
            side1_depth=str(d["side1_depth"]), side2_depth=str(d["side2_depth"]),
            jacoby=False, bf16=False,
            c_api_prov={k: str(d[k]) for k in d.files if k.startswith("c_api")})
        with pytest.raises(ValueError, match="jacoby"):
            combine_head_to_head(str(tmp_path / "runs"), n_bootstrap=50,
                                 do_print=False)


class TestPlaySidesCpuOnly:
    """prob5 play sides refuse any GPU request."""

    @staticmethod
    def _gpu_net(net):
        """A net off the CPU (meta device stands in for CUDA)."""
        import torch
        net.to("meta")
        for p in net.parameters():
            p.data = torch.empty(p.shape, device="meta")
        return net

    def _check(self, make, net):
        with pytest.raises(ValueError, match="CPU only"):
            make(net, device="cuda")
        with pytest.raises(ValueError, match="CPU only"):
            make(self._gpu_net(net))

    def test_prob5(self):
        from model import ProbNetwork
        from prob_agent import ProbAgent
        self._check(ProbAgent, ProbNetwork(hidden_sizes=[8]))
