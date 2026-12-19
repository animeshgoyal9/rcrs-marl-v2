"""Tests for the GML map/scenario loader."""

from rcrs_marl.sim.gml_loader import _parse_scenario, load_original_map


def test_parse_scenario_skips_xml_comments(tmp_path):
    """Commented-out scenario entries must not leak into the parsed ids."""
    p = tmp_path / "scenario.xml"
    p.write_text(
        """<rcr:scenario xmlns:rcr="urn:roborescue:map:scenario">
          <!-- <rcr:firebrigade rcr:location="999"/> -->
          <rcr:firebrigade rcr:location="111"/>
          <!--
          <rcr:refuge rcr:location="888"/>
          <rcr:fire rcr:location="777"/>
          -->
          <rcr:refuge rcr:location="222"/>
          <rcr:fire rcr:location="333"/>
        </rcr:scenario>""",
        encoding="utf-8",
    )
    refuges, fires, brigades = _parse_scenario(p)
    assert brigades == ["111"]
    assert refuges == ["222"]
    assert fires == ["333"]


def test_test_map_scenario_ids():
    """Documents a quirk: the test map's scenario names two fire brigades
    (256 and 255), but 256 is not a building in map.gml, so only 255
    survives the building filter. Agent placement cycles over the
    surviving ids (see GmlCity)."""
    gml = load_original_map("test").normalized()
    assert gml.brigade_ids == ["255"]
    assert gml.refuge_ids == ["255"]
    assert gml.fire_ids == ["248"]
    assert gml.n_buildings == 37
