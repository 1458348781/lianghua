"""Reuse the sealed sixteen-column envelope calculation with exactly three additional legs."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from research import static_envelope_3015 as envelope
from research.common import read_json,write_json

BASE=envelope.OUT
OUT=BASE/"expanded"
BATCH=BASE.parent
ADDITIONS=[
    ("R72_drawdown_sizing","target3015-20261124/R72","returns.parquet","candidate_1.0_","name=='candidate' and cost==1"),
    ("R72_matched_equal","target3015-20261124/R72","returns.parquet","matched_equal_1.0_","name=='matched_equal' and cost==1"),
    ("R73_universal","target3015-20261124/R73","returns.parquet","candidate_1.0_","name=='candidate' and cost==1"),
]


def original_files():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in BASE.iterdir() if p.is_file()}


def main():
    assert (OUT/"diagnosis.json").is_file()
    sealed=original_files()
    control_cols=[f"equal_control_1.0_{p}" for p in range(20)]
    r70=pd.read_parquet(BATCH/"R70/returns.parquet",columns=control_cols)
    r73=pd.read_parquet(BATCH/"R73/returns.parquet",columns=control_cols)
    pd.testing.assert_frame_equal(r70,r73,check_exact=True)
    cols=["phase","behavior_hash"]
    def hashes(r):
        return pd.read_csv(BATCH/r/"development.csv").query("cost==1 and name=='equal_control'")[cols].set_index("phase").sort_index()
    pd.testing.assert_frame_equal(hashes("R70"),hashes("R73"),check_exact=True)
    # Only the source list and the destination change. Solver, audit tolerances and certificates are identical.
    with patch.object(envelope,"OUT",OUT),patch.object(envelope,"SOURCES",envelope.SOURCES+ADDITIONS):
        envelope.main()
    before=pd.read_csv(BASE/"frontier.csv").set_index("phase")
    after=pd.read_csv(OUT/"frontier.csv").set_index("phase")
    diff=after.join(before[["upper_cagr"]].rename(columns={"upper_cagr":"original_16_upper"}))
    diff["enlargement"]=diff.upper_cagr-diff.original_16_upper
    assert (diff.enlargement>=-2e-9).all()
    diff.to_csv(OUT/"comparison-to-original.csv")
    assert original_files()==sealed
    comparison=dict(original_columns=16,expanded_columns=19,added=[t[0] for t in ADDITIONS],
                    duplicate="R73.equal_control == R70.equal_control",identical_return_cells=r70.size,
                    identical_trade_hashes=20,original_unchanged=sealed,new_solver_sha256=sha256(Path(envelope.__file__).read_bytes()).hexdigest(),
                    expansion_code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(OUT/"expansion-audit.json",comparison)
    result=read_json(OUT/"result.json")
    with (OUT/"结论.md").open("a",encoding="utf-8") as file:
        file.write(f"""

## 相对最初 16 列的扩展

在原 15 个账户与现金上，增入 R72 当时可知的风险限额配置、其同池等权股票对照，以及 R73 的股票／黄金动态配置。R73 固定各半对照的 {r70.size:,} 个逐日收益和 20 个账户的逐笔行为指纹均与 R70 既有固定各半完全一致，只计一列。最终合计 18 个账户和现金，逐项校核 360 份归一净值。原 16 列的登记及全部证书哈希均保持一致。[扩展复核](expansion-audit.json) · [各起点上界增量](comparison-to-original.csv)
""")
    print(result)


if __name__=="__main__":
    main()
