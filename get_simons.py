"""Download a pinned, source-selected Simons corpus without credentials."""
import json, hashlib, time, concurrent.futures, urllib.request as web
from pathlib import Path
REV="19da009c79f88b5e5bc92f8efd34e55f276e007d"
MAIN="australian-electricity-demand batch-distillation borealis camels-de cesnet eia930 factorynet-cnc freshretailnet london-smart-meters metro-traffic national-illness pedestrian-counts pems-bay pems-districts project-tycho residential-pv-power smart subseasonal subseasonal-precip telecomts-real umass-sundance ushcn-daily wiki-daily-100k wind-farms wind-power".split()
COV="asos_temperature_mos battery_drive_cycles bts_airport_schedule city_load_weather_forecast cpc_monthly_outlook dk_wind_solar_dayahead eia930_ba_load_weather eia930_ba_solar_weather eia930_ba_wind_weather eia930_demand_da eia930_subregion_load_weather fi_rail_timetable gb_gsp_solar_nwp hotel_bookings_otb64 london_dtou_tariff mbta_planned_disruptions nist_nzertf_house noaa_tide_predictions nwm_streamflow_forecast nz_node_price_schedule panasonic_battery_drive_cycles pvdaq_site_solar_weather rfc_river_forecasts stofs_water_level_forecast surfrad_solar_hrrr swpc_f107_45day swpc_kp_forecast tennessee_eastman_setpoints us_ba_load_mos".split()
BASE="https://huggingface.co/"
REPO="abel-lab/Simons-Pretrain"
root=Path("inputs")
root.mkdir(exist_ok=True)
def match(name):
    a=name.split("/")
    return name in {"manifest.json","NOTICE.md","README.md"} or (
        len(a)==3 and a[1] in {"univariate":MAIN,"covariates":COV}.get(a[0],[])
        and a[2].startswith("train-") and name.endswith(".parquet"))
def verify(p,r):
    if not p.exists() or p.stat().st_size!=r["size"]: return False
    if "lfs" in r:
        with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()==r["lfs"]["sha256"]
    data=p.read_bytes()
    return hashlib.sha1(b"blob %d\0"%len(data)+data).hexdigest()==r["blobId"]
def grab(r):
    name=r["rfilename"]
    p=root/"simons"/name
    p.parent.mkdir(parents=True,exist_ok=True)
    if verify(p,r): return
    tmp=p.with_suffix(p.suffix+".part")
    for k in range(5):
        try:
            uri=BASE+"datasets/"+REPO+"/resolve/"+REV+"/"+name
            with web.urlopen(uri,timeout=90) as src, tmp.open("wb") as f:
                while buf:=src.read(1024*1024): f.write(buf)
            if not verify(tmp,r): raise ValueError("content mismatch")
            tmp.replace(p)
            print("ready",name,r["size"],flush=True)
            return
        except Exception as e:
            print("retry",name,type(e).__name__,getattr(e,"code",None),flush=True)
            time.sleep(2**k)
    raise RuntimeError(name)
if __name__=="__main__":
    pinned=Path(__file__).with_name("simons_files.json")
    if pinned.is_file():
        rows=json.loads(pinned.read_text())
    else:
        meta=json.load(web.urlopen(BASE+"api/datasets/"+REPO+"/revision/"+REV+"?blobs=true",timeout=60))
        assert meta["sha"]==REV
        rows=[x for x in meta["siblings"] if match(x["rfilename"])]
    assert {x["rfilename"].split("/")[1] for x in rows if "/" in x["rfilename"]}==set(MAIN+COV)
    (root/"selected.json").write_text(json.dumps(rows,indent=2))
    print(len(rows),sum(r["size"] for r in rows),flush=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(grab,sorted(rows,key=lambda r:r["size"])))
    print("COMPLETE",flush=True)
