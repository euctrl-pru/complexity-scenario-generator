import pytest
from shapely.geometry import Point

from csgen.model import DRIVERS, Airspace, Options, Plan


def test_rectangle_airspace_bounds_and_centre():
    a = Airspace.rectangle((50, 5), 200, 200, 245, 410)
    minx, miny, maxx, maxy = a.polygon.bounds
    assert miny == pytest.approx(50 - 100 / 60, abs=1e-3)
    assert maxy == pytest.approx(50 + 100 / 60, abs=1e-3)
    assert a.polygon.contains(Point(5, 50))
    assert (a.fl_min, a.fl_max) == (245, 410)


def test_options_defaults():
    o = Options()
    assert o.resolution is False and o.sim_dt_s == 5 and o.sample_s == 5
    assert o.wind is None
    assert o.start_time.isoformat() == "2026-01-01T00:00:00+00:00"


def test_plan_defaults_and_drivers():
    a = Airspace.rectangle((50, 5), 100, 100, 245, 410)
    p = Plan("x", 1, a, 3600, [], [], [], Options())
    assert p.flights == [] and len(DRIVERS) == 16
