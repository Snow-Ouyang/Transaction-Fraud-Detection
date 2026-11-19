"""Recorded path-only recovery from denied hardlink creation; no fit was repeated."""
import subprocess,sys
from run_comparison import *

if __name__=='__main__':
    check()
    repairs=[HERE/'resume_comparison.py',HERE/'replay_paths.py']
    record=HERE/'qa/runtime_path_repair.json'
    detail=dict(reason='WinError5 creating raw CSV hardlinks; occurred before any fit.',
        adaptation='Original code cells unchanged; after config cell1 override DATA_DIR and OUT_DIR only. No raw copy, model, feature, parameter, CV or threshold change.',
        original_manifest_preserved=True,new_fits_repeated=0,hashes={str(x):sha256(x) for x in repairs})
    if record.exists():assert read(record)==detail
    else:write_json(record,detail)
    progress('literal replay; data/output path-only configuration recovery')
    subprocess.run([sys.executable,'-u',str(HERE/'replay_paths.py')],check=True)
    progress('teammate forward comparison');teammate_forward()
    progress('our6block comparison');our_blocks();summarize()
    # Correct the original plan's hardlink wording without editing frozen sources/protocol.
    path=HERE/'REPORT.md';text=path.read_text(encoding='utf-8')
    text=text.replace('仅工作目录原始CSV硬链接适配及执行后记录。','原始CSV硬链接被权限拒绝，改为原配置单元后仅覆盖DATA_DIR/OUT_DIR；全部算法源码保持原样，详见qa/runtime_path_repair.json。')
    path.write_text(text,encoding='utf-8')
    assert all(sha256(Path(k))==v for k,v in detail['hashes'].items());check()
    print('ALL_COMPLETE_PATH_ONLY_RECOVERY',flush=True)
