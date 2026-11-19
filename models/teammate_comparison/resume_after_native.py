"""Continue after original seven fits; only metadata QA is repaired."""
from run_comparison import *
import finalize_native

if __name__=='__main__':
    check();finalize_native.main()
    progress('native7fits complete; teammate forward comparison')
    teammate_forward();progress('our6block comparison');our_blocks();summarize()
    path=HERE/'REPORT.md';text=path.read_text(encoding='utf-8')
    text=text.replace('仅工作目录原始CSV硬链接适配及执行后记录。','硬链接被权限拒绝，原配置单元后仅覆盖DATA_DIR/OUT_DIR；全部算法源码不变，见qa/runtime_path_repair.json。')
    text+='\n原样7拟合后的元数据QA因CatBoost构造时规范化移除thread_count=-1而停止，已通过原构造调用观察、原生参数及原输出/NPZ逐值核对完成恢复；没有重训这7次拟合。见qa/native_metadata_recovery.json。\n'
    path.write_text(text,encoding='utf-8');check();print('ALL_COMPLETE_AFTER_METADATA_RECOVERY',flush=True)
