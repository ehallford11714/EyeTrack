"""Bundle anonymous study results and export the 100-field table."""
from pathlib import Path
import json,csv,sys


def compile_report(folder,target):
    def read(name):
        return json.loads((folder/(name+".json")).read_text("utf8"))
    result={k:read(k) for k in ("hundred","order","lift","engine","rhythm","validation")}
    (target/"comparison.json").write_text(json.dumps(result,indent=1),encoding="utf8")
    with (folder/"EyeTrack-100-fields.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["field","family","measurement","correct","total","single_field_accuracy","group_removal_delta_pp","lower95_pp","upper95_pp"])
        for item in result["hundred"]["features"]:
            group=next(g["contribution"] for g in result["hundred"]["ablation"] if g["name"]==item["group"])
            w.writerow([item[k] for k in ("index","group","feature","correct","n","accuracy")]+
                       [round(x*100,3) for x in [group["delta"],*group["delta_ci"]]])


if __name__=="__main__":
    compile_report(Path(sys.argv[1]),Path(__file__).resolve().parent)
