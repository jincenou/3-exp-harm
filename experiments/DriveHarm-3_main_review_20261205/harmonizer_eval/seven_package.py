"""Create Mac-viewable media and compact reproducibility bundles after verification."""
from pathlib import Path
import zipfile
from .common import ROOT, sha, read_json, save_json

RUN=ROOT/'runs/seven_metrics_512x288_20261206'


def main():
    integrity=read_json(RUN/'audit/final_integrity.json');assert integrity['status']=='passed'
    assert integrity['summary_sha256']==sha(RUN/'evaluation/metrics_summary.json')
    assert integrity['report_sha256']==sha(RUN/'evaluation/evaluation_report.md')
    assert read_json(RUN/'audit/scientific_review.json')['status']=='passed_for_evaluation_scope'
    target=RUN/'downloads';target.mkdir(exist_ok=True)
    previous={Path(r['path']).name:r for r in read_json(target/'packages.json')} if (target/'packages.json').exists() else {}
    records=[]
    for name,paths in [('七指标_视频图片与曲线_20261206.zip',list((RUN/'media').iterdir())),
        ('七指标_结果与复现材料_20261206.zip',list((RUN/'evaluation').iterdir())+list((RUN/'audit').glob('*'))+
            list((RUN/'sources').glob('*'))+list((RUN/'logs').glob('*.log'))+
            list((RUN/'methods').glob('*/complete.json'))+list((RUN/'methods').glob('*/asset_fid.json'))+
            list((RUN/'methods').glob('*/detections.jsonl'))+list((ROOT/'harmonizer_eval').glob('seven_*.py'))+
            [ROOT/'七指标评测运行指南_20261206.md',ROOT/'长序列与Self-Rollout后续实验目标_20261206.md'])]:
        archive=target/name;members=[]
        if name in previous and name.startswith('七指标_视频') and archive.exists():
            before=previous[name]
            if sha(archive)==before['sha256'] and all((RUN/m['name']).is_file() and sha(RUN/m['name'])==m['sha256'] for m in before['members']):
                records.append(before);print('PACKAGE_UNCHANGED',name,flush=True);continue
        with zipfile.ZipFile(archive.with_suffix('.part'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for p in sorted(set(paths)):
                if not p.is_file() or p.name.endswith('.lock') or p.name in ('package.log','goal_scope_status.json'):continue
                arc=str(p.relative_to(RUN)) if p.is_relative_to(RUN) else 'project/'+str(p.relative_to(ROOT))
                z.write(p,arcname=arc);members.append({'name':arc,'bytes':p.stat().st_size,'sha256':sha(p)})
            z.writestr('下载说明.txt','本包供Mac本地查看和结果复查。MP4为H.264，PNG/PDF为白底图。\n'
                '复现材料不是包含数据和模型的独立安装包；服务器保留所有原预测、完整特征缓存及指标权重。\n'
                '复算请在原仓库使用evaluation/run_evaluation.sh，先阅读project目录中的七指标运行指南。\n'
                'Self-Rollout正式训练尚未完成，不能将七指标评分完成当作整个研究完成。\n')
        archive.with_suffix('.part').replace(archive)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            assert all(not n.startswith('/') and '..' not in Path(n).parts for n in z.namelist())
        records.append({'path':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive),'members':members,'zip_crc_verified':True})
        print('PACKAGED',archive.name,archive.stat().st_size,flush=True)
    save_json(target/'packages.json',records)


if __name__=='__main__':main()
