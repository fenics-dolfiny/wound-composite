"""Configuration files, launcher overrides and material input checks."""

import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest

from imppy import config


def test_merge_keeps_defaults_and_checks_overrides() -> None:
    defaults = {"time": {"cfl": 0.5}}
    updated = config._merge(
        defaults, {"_notes": "units", "time": {"_comment": "fraction", "cfl": 0.3}}
    )
    assert updated == {"time": {"cfl": 0.3}}
    assert defaults == {"time": {"cfl": 0.5}}
    with pytest.raises(KeyError, match="unknown configuration section"):
        config._merge(defaults, {"step": {}})
    with pytest.raises(TypeError, match="must be an object"):
        config._merge(defaults, {"time": 1})
    with pytest.raises(KeyError, match="unknown parameter"):
        config._merge(defaults, {"time": {"cfll": 0.1}})


def test_commented_inputs(tmp_path: Path) -> None:
    """Preserve escaped strings, token boundaries and error locations."""
    path = tmp_path / "input.json"
    citation = 'source "a//b" /*literal*/ C:\\file'
    path.write_text('/* " */ {"notes": ' + json.dumps(citation) + "} // end")
    assert config.load_json_table(str(path)) == {"notes": citation}
    for document, reason in (
        ('{"a":1/* x */2}', "line 1, column 14"),
        ("{/* a\nb */  ,}", "line 2, column 7"),
        ('{"a":/*', "Unterminated block comment"),
        ("[]", "JSON OBJECT"),
    ):
        path.write_text(document)
        with pytest.raises(ValueError, match=reason) as exc:
            config.load_json_table(str(path))
        assert str(path) in str(exc.value)
    with pytest.raises(ValueError, match="paths must differ"):
        config.ConfigInput.load(path, advanced_json=path)
    path.unlink()
    with pytest.raises(ValueError, match="cannot read") as exc:
        config.ConfigInput.load(path)
    assert str(path) in str(exc.value)


def test_dump_config_cli(capsys: pytest.CaptureFixture[str]) -> None:
    from imppy.tools import dump_config

    with patch.dict("os.environ", IMPY_TEND="0.025", clear=True), patch("sys.argv", ["dump"]):
        dump_config.main()
    assert json.loads(capsys.readouterr().out)["time"]["t_end"] == 0.025
    for args, reason in (
        (["--advanced-config", "b"], "provide both"),
        (["--config", "a", "--advanced-config", "a"], "paths must differ"),
    ):
        with patch("sys.argv", ["dump", *args]), pytest.raises(SystemExit) as exc:
            dump_config.main()
        captured = capsys.readouterr()
        assert exc.value.code == 2 and not captured.out and reason in captured.err


def test_strain_limit_provenance() -> None:
    from imppy.constitutive.johnson_cook import eqp_calib_of, eqp_cap_of

    # A numerical default does not establish a fitted range.
    cap = eqp_cap_of({"eqp_hardening_cap": 0.5}, 1.0)
    assert eqp_calib_of({}, *cap) == (0.5, "saturation-cap")
    assert eqp_calib_of({}, *eqp_cap_of({}, 1.0)) == (float("inf"), "undeclared")
    card = {"eqp_calibration_max": 0.25, "eqp_calibration_source": "test data"}
    assert eqp_calib_of(card, *cap) == (0.25, "card")
    assert eqp_calib_of({**card, "eqp_calibration_max": "unknown"}, *cap)[1] == "card-unknown"
    with pytest.raises(ValueError, match="source"):
        eqp_calib_of({"eqp_calibration_max": 0.25}, *cap)
    for value in (0.0, float("nan")):
        with pytest.raises(ValueError, match="calibration_max"):
            eqp_calib_of({**card, "eqp_calibration_max": value}, *cap)
        with pytest.raises(ValueError, match="hardening_cap"):
            eqp_cap_of({"eqp_hardening_cap": value}, 1.0)


def test_launcher_overrides(capsys: pytest.CaptureFixture[str]) -> None:
    """Each rank resolves the same settings. Only rank zero warns."""
    for variable in ("KN_SCALE", "DISTRIBUTED", "MPI_MIN_ITEMS", "PARTITION_WORK_FILE"):
        name = f"IMPY_{variable}"
        with (
            patch.dict("os.environ", {name: "1"}, clear=True),
            pytest.raises(ValueError, match=name),
        ):
            config.ConfigInput.load()
    with patch.dict("os.environ", IMPY_USE_MPI="yes", clear=True):
        with pytest.raises(ValueError, match="0 or 1"):
            config.ConfigInput.load()
    for rank in ("1", "0"):
        with patch.dict(
            "os.environ",
            clear=True,
            IMPY_USE_MPI="1",
            IMPY_THREADS="4",
            OMPI_COMM_WORLD_RANK="bad",
            PMI_RANK="-1",
            PMIX_RANK=rank,
        ):
            inputs = config.ConfigInput.load()
            cfg = config.build_config(inputs=inputs)
            assert cfg.parallel.use_mpi and cfg.kernels.use_cpp
            assert inputs.raw["output"]["threads"] == 4 and cfg.output.threads == 1
            warning = capsys.readouterr().err
            assert warning.count("one computational thread") == int(rank == "0")
    with patch.dict("os.environ", IMPY_USE_MPI="1", IMPY_USE_CPP="0", clear=True):
        with pytest.raises(ValueError, match="explicit Python"):
            config.build_config()


@pytest.fixture
def aluminium() -> dict[str, object]:
    path = Path(config.__file__).with_name("materials.json")
    card = json.loads(path.read_text())["plates"]["AL2024-T3"]
    assert isinstance(card, dict)
    return card


def test_wave_speeds_preserve_range(aluminium: dict[str, object]) -> None:
    """Check isotropic waves even when modulus/density is out of range."""
    # The auxetic case also overflows twice the shear modulus.
    for young, rho, nu in ((7e10, 2700, 0.3), (1e-300, 1e100, 0), (1.5e308, 1e-50, -0.25)):
        aluminium.update(E=young, rho=rho, nu=nu)
        body = config._body_properties("trial", aluminium, eqp_hardening_cap=None, rho_scale=4)
        poisson = Decimal(nu)
        scale = Decimal(young) / (4 * Decimal(rho) * (1 + poisson))
        cp = (scale * (1 - poisson) / (1 - 2 * poisson)).sqrt()
        cs = (scale / 2).sqrt()
        assert body.rho == 4 * rho and aluminium["rho"] == rho
        assert body.c_p == pytest.approx(float(cp), rel=2e-15, abs=0)
        assert body.c_s == pytest.approx(float(cs), rel=2e-15, abs=0)
    aluminium.update(E=1e308, rho=1e-320, nu=0.0)
    with pytest.raises(ValueError, match="c_p must be finite"):
        config._body_properties("trial", aluminium, eqp_hardening_cap=None)


_MISSING = object()


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("rho", _MISSING, "missing required field"),
        ("jc_strength.A", _MISSING, "jc_strength missing"),
        ("jc_damage.D1", _MISSING, "jc_damage missing"),
        ("damage_evolution.G_f", _MISSING, "damage_evolution missing"),
        ("source", " ", "citation"),
        ("rho", True, "numeric"),
        ("rho", 10**400, "representable"),
        ("nu", 0.5, "nu must lie"),
        ("E", 0, "E must be > 0"),
        ("eqp_hardening_cap", "none", "eqp_hardening_cap"),
        ("jc_strength", [], "mapping"),
        ("jc_strength.A", -1, "A must be >= 0"),
        ("jc_strength.B", float("inf"), "B must be finite"),
        ("jc_strength.typo", 1, "unknown field"),
        ("jc_strength.rate_law", "auto", "rate_law must explicitly"),
        ("jc_strength.rate_law_source", "", "citation"),
        ("thermal.alpha_source", "", "alpha_source"),
        ("thermal.alpha_status", "unknown", "alpha_status"),
        ("thermal.Tmelt", 293, "Tmelt > Troom"),
        ("no_fracture_model", "", "non-empty declaration"),
        ("no_fracture_model", "disabled", "contradict"),
        ("jc_damage", None, "must declare"),
        ("jc_damage.convention", "auto", "convention"),
        ("jc_damage.rate_law", "auto", "rate_law"),
        ("jc_damage.domain", " ", "non-empty string"),
        ("damage_evolution.applicability", "", "non-empty prose"),
        ("damage_evolution.status", "unknown", "status"),
        ("damage_evolution.law", "linear", "exponential-energy"),
        ("damage_evolution.source", "", "citation"),
    ],
)
def test_invalid_material_field(
    aluminium: dict[str, object], field: str, value: object, reason: str
) -> None:
    section, _, key = field.rpartition(".")
    target = aluminium[section] if section else aluminium
    assert isinstance(target, dict)
    if value is _MISSING:
        del target[key]
    else:
        target[key] = value
    with pytest.raises(ValueError, match=reason) as exc:
        config._body_properties("trial", aluminium, eqp_hardening_cap=None)
    assert "trial" in str(exc.value)
