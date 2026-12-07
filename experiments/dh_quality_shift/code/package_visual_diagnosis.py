from pathlib import Path
from PIL import Image
import json, shutil, hashlib, re, zipfile
root=Path('/mnt/ojc/workplace2/dh_quality_shift')
diag=root/'review/visual_diagnosis_20261203'
out=diag/'download'
out.mkdir(exist_ok=True)
pairs=[
 ('trained_adapters/01_suv.png','01_训练后灰雾与柔化.png'),
 ('trained_adapters/02_postal_truck.png','02_训练后残影.png'),
 ('reconstruction/vae_A03_production.png','03_行人结构与VAE对照.png'),
 ('assets/04_vae_local_control.png','04_细结构与VAE对照.png'),
 ('assets/03_ground_contact_residual.png','05_接地问题.png'),
]
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest=[]
doc=(root/'视觉问题调研_20261203.md').read_text()
for src,name in pairs:
 a,b=diag/src,out/name;shutil.copyfile(a,b)
 assert sha(a)==sha(b)
 with Image.open(b) as im:
  im.verify()
 with Image.open(b) as im:
  assert im.convert('RGB').getpixel((0,0))==(255,255,255)
  dims=list(im.size)
 manifest.append(dict(file=name,source=str(a),sha256=sha(b),dimensions=dims))
 doc=doc.replace('review/visual_diagnosis_20261203/'+src,name)
receipts=out/'记录';receipts.mkdir(exist_ok=True)
for src,name in [
 ('vae_control/receipt.json','vae_receipt.json'),
 ('trained_adapters/sources.json','trained_sources.json'),
 ('assets/source_receipt.json','asset_sources.json'),
 ('assets/vae_local_source_receipt.json','asset_vae_sources.json'),
 ('reconstruction/source_receipt.json','reconstruction_sources.json'),
 ('github_review.json','github_review.json')]:
 shutil.copyfile(diag/src,receipts/name)
doc=doc.replace('review/visual_diagnosis_20261203/vae_control/receipt.json','记录/vae_receipt.json')
doc=doc.replace('review/visual_diagnosis_20261203/','记录/')
(out/'报告.md').write_text(doc)
(out/'先读我.txt').write_text('先看01、02：官方B0与训练后B1/B2/B3。03、04：VAE-only与完整模型的局部比较。05：阴影和接地残留。\n所有图都是现有真实结果的同坐标对照，白底、少字。图中GT为对应实拍。VAE-only仅做编解码。\n具体观察、GitHub来源和结论边界见报告.md。不要由这几张图估计问题发生率。\n')
for url in re.findall(r'\]\(([^)]+)\)',doc):
 if '://' not in url:assert (out/url).exists(),url
checks=dict(status='passed',png_count=5,images=manifest,local_report_links='all resolved',new_vae_receipt_sha256=sha(diag/'vae_control/receipt.json'))
(receipts/'package_validation.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
zip_path=root/'delivery/视觉问题核查_20261203.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(out.rglob('*')):
  if p.is_file():z.write(p,Path('视觉问题核查_20261203')/p.relative_to(out))
with zipfile.ZipFile(zip_path) as z:assert z.testzip() is None
result=dict(status='passed',zip=str(zip_path),bytes=zip_path.stat().st_size,sha256=sha(zip_path),figures=5)
(diag/'delivery_receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))

