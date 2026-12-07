from pathlib import Path
import json
RUN=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
pairs={}
for branch in ["B1","B2"]:
 left=RUN/"probes_v2"/f"{branch}_512_gpu"
 right=RUN/"probes_gpu_repeat"/f"{branch}_512_gpu"
 if not (right/"result.json").exists():
  pairs[branch]={"status":"pending"};continue
 a=read(left/"result.json");b=read(right/"result.json")
 if a["status"]!="passed" or b["status"]!="passed":
  pairs[branch]={"status":"run_not_passed"};continue
 steps=[]
 for i in [1,2]:
  x=read(left/f"update{i}_hashes.json");y=read(right/f"update{i}_hashes.json")
  u=a["updates"][i-1];v=b["updates"][i-1]
  steps.append({"step":i,"output_hashes_equal":all(m["output_hash"]==n["output_hash"] for m,n in zip(u["micros"],v["micros"])),"max_absolute_loss_difference":max(abs(m["loss"]-n["loss"]) for m,n in zip(u["micros"],v["micros"])),"grad_norm_left":u["grad_norm"],"grad_norm_right":v["grad_norm"],"mismatch_counts":{k:sum(x[k][n]!=y[k].get(n) for n in x[k]) for k in x}})
 exact=all(s["output_hashes_equal"] and not any(s["mismatch_counts"].values()) for s in steps)
 pairs[branch]={"status":"bitwise_equal" if exact else "ordinary_gpu_path_not_bitwise_repeatable","initial_parameters_equal":read(left/"initial_parameter_hashes.json")==read(right/"initial_parameter_hashes.json"),"samples_equal":read(left/"samples.json")==read(right/"samples.json"),"steps":steps}
result={"scope":"Same script, physical GPU, input windows, seeds, model initialization, precision and optimizer. Two independent executions; two updates each.","comparisons":pairs,"cpu_offload_equivalence_established":False}
(RUN/"repeat_comparison.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))
