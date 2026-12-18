#!/bin/bash
## Whole analysis in one go, on any machine, from results/main and results/main_no_overlap:
##   1. results/compare_all/<version>_{overlap,no_overlap}/<campaign> -> symlinks into main*/<version>/
##   2. plot_all.py parses every run once      -> results/compare_all/parsed/runs.csv
##   3. plot_story.py                           -> <out>/01_baseline ... 06_cycle_time, summary.md
##   4. graph_vs_baseline.py (+ profiles/graph_analysis*) -> <out>/02_graphs/characterization/
##
##   tools/analyze_all.sh                          # out = plots/            (LUMI)
##   tools/analyze_all.sh --out plots_dardel --machine Dardel
## Python: $EXP_PYTHON, else python3 (needs matplotlib; on LUMI /opt/cray/pe/python/3.11.7/bin/python3).
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=$root/plots machine=""
while (( $# > 0 )); do
	case $1 in
		--out) out=$(realpath -m "$2"); shift ;;
		--machine) machine=$2; shift ;;
		*) sed -n 's/^## \{0,1\}//p' "$0"; exit 2 ;;
	esac
	shift
done
py=${EXP_PYTHON:-python3}
"$py" -c "import matplotlib" 2>/dev/null || { echo "$py has no matplotlib: set EXP_PYTHON" >&2; exit 1; }

# 1. version folders for the cross-version plots (relative symlinks: the tree can be copied)
ca=$root/results/compare_all
versions=()
for tag in main main_no_overlap; do
	ov=overlap; [[ $tag == main_no_overlap ]] && ov=no_overlap
	for vdir in "$root/results/$tag"/*/; do
		v=$(basename "$vdir"); [[ $v == jobs ]] && continue
		mkdir -p "$ca/${v}_$ov"
		for c in "$vdir"*_scaling_*; do
			[[ -d $c ]] && ln -sfn "../../$tag/$v/$(basename "$c")" "$ca/${v}_$ov/$(basename "$c")"
		done
		versions+=("${v}_$ov")
	done
done
(( ${#versions[@]} )) || { echo "no results under $root/results/main*" >&2; exit 1; }
vlist=$(IFS=,; echo "${versions[*]}")
base=before_overlap; [[ " ${versions[*]} " == *" before_overlap "* ]] || base=${versions[0]}
echo "versions: $vlist (base $base)"

# 2. parse once (plot_all also writes its own detailed plots there)
"$py" "$root/analysis/plot_all.py" "$ca" --versions "$vlist" --base "$base" --out "$ca/parsed"
mkdir -p "$out/data"
cp "$ca/parsed/runs.csv" "$out/data/runs.csv"

# 3. story plots, 4. graph characterization
"$py" "$root/analysis/plot_story.py" --runs "$out/data/runs.csv" --out "$out" ${machine:+--machine "$machine"}
"$py" "$root/analysis/graph_vs_baseline.py" --runs "$out/data/runs.csv" --out "$out/02_graphs/characterization" \
	--refresh ${machine:+--machine "$machine"}
echo "done: $out"
