S=${QB:-$HOME/qwen4-bench}
for t in "$@"; do f=$S/opt/bench_$t.out; printf "%-6s " $t; awk '/^=== HILLCLIMB/{p=1;next} p&&/^(short|smoke|long)/{printf "%s %s ms/tok %s cyc %s len | ",$1,$3,$4,$5} END{print ""}' $f | sed 's/short_code_g/code/;s/short_math_g/math/;s/smoke_budget_s/smoke/;s/long_76k_g/long/'; done
