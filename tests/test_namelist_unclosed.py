"""A namelist entry missing its </entry> (as in E3SM's EAM namelist_definition.xml)
must not absorb the descriptions of the entries that follow it."""

from kb_assistant.ingest.cime_xml import parse_namelist

XML = """<?xml version="1.0"?>
<namelist_definition>
<entry id="history_waccm" type="logical" group="phys_ctl_nl" valid_values="">
Switch for WACCM output.
Default: .true.
</entry>
<entry id="fix_g1_err_ndrop" type="logical" group="phys_ctl_nl" valid_values=".true.,.false.">
Switch to fix a bug in ndrop.F90.
Default: .false.

<entry id="history_clubb" type="logical" group="phys_ctl_nl" valid_values="">
Switch for diagnostics specific to CLUBB.
Default: .true.
</entry>
<entry id="crm_accel_uv" type="logical" group="phys_ctl_nl" valid_values="">
Turn on CRM acceleration for u,v.
</entry>
</namelist_definition>
"""


def test_unclosed_entry_keeps_only_its_own_description(tmp_path):
    f = tmp_path / "components" / "eam" / "namelist_definition.xml"
    f.parent.mkdir(parents=True)
    f.write_text(XML)
    facts = {x.key: x for x in parse_namelist(f, "components/eam/namelist_definition.xml")}
    assert set(facts) == {"history_waccm", "fix_g1_err_ndrop", "history_clubb", "crm_accel_uv"}
    d = facts["fix_g1_err_ndrop"].data["desc"]
    assert d == "Switch to fix a bug in ndrop.F90. Default: .false."
    assert "CLUBB" not in d and "CRM" not in d
    assert facts["history_clubb"].data["desc"] == "Switch for diagnostics specific to CLUBB. Default: .true."
    assert facts["fix_g1_err_ndrop"].line == 7
