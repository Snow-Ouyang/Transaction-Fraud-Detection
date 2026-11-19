"""Windows spawn recovery: unique module name avoids historical script collision.
Original ten completed fits and frozen sources remain unchanged.
"""
from pathlib import Path
import importlib.util,sys

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('teammate_comparison_engine',HERE/'run_comparison.py')
engine=importlib.util.module_from_spec(spec)
sys.modules['teammate_comparison_engine']=engine
spec.loader.exec_module(engine)

if __name__=='__main__':
    engine.check()
    assert engine.read(HERE/'native/qa.json')['all_passed']
    assert all((HERE/'runs'/('teammate_forward_'+f['name'])/'result.json').exists() for f in engine.read(HERE/'protocol.json')['folds'])
    engine.write_json(HERE/'qa/spawn_recovery.json',dict(reason='Windows spawn inherited sys.path placing capacity_comparison before this experiment; same run_comparison module name resolved to wrong historical script.',
        fix='Load frozen experiment runner by exact absolute path under unique teammate_comparison_engine module name in parent and every spawned process.',
        completed_fits_reused=10,retrained_fits=0,remaining_planned_fits=12,original_sources_preserved=True,
        launcher_sha256=engine.sha256(HERE/'resume_block_comparison.py')))
    engine.progress('resuming12 own block fits; prior10 fits reused')
    engine.our_blocks();engine.summarize()
    report=HERE/'REPORT.md';text=report.read_text(encoding='utf-8')
    text=text.replace('仅工作目录原始CSV硬链接适配及执行后记录。','原始CSV硬链接被权限拒绝，改为原配置单元后仅覆盖DATA_DIR/OUT_DIR；全部原算法源码保持不变。')
    text+='\n执行恢复：原样7拟合后thread_count=-1元数据规范化检查已从原输出恢复QA；之后Windows spawn同名模块冲突通过唯一模块名的绝对路径入口修复，完成的10次拟合保留未重训。原始失败日志和冻结来源保留，见qa/native_metadata_recovery.json及qa/spawn_recovery.json。\n'
    report.write_text(text,encoding='utf-8')
    engine.check();print('ALL_COMPLETE_SPAWN_RECOVERY',flush=True)
