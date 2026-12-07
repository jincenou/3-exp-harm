"""Archive preliminary visual observations; these are not the adopted taxonomy."""
from collections import Counter, defaultdict
from .common import ROOT, RUN, sha, read_json, save_json, lines
from .merge_data import write_rows

OUT = ROOT / 'runs/scene_type_512x288_20261205'
OPEN = {'scene-0064', 'scene-0225', 'scene-0741', 'scene-0816'}
GREEN = {'scene-0013', 'scene-0052'}
MIXED = {'scene-0030', 'scene-0031'}
NOTES = {
 '0002':'办公楼、路口和树木；后视为高层建筑街道。',
 '0003':'停车闸口驶向楼宇间街道；不将停车场解释为郊区。',
 '0004':'高层楼宇间路口与施工围挡。',
 '0005':'树荫道路旁可见办公建筑；后视为楼宇街道。',
 '0006':'树荫和施工围挡，沿线办公楼清晰可见。',
 '0009':'建筑沿线道路与路边车辆，局部树木遮挡。',
 '0011':'大型办公建筑、道路施工车辆。',
 '0013':'三张前视以绿化和低层屋顶为主；不能由此确定郊区行政位置。',
 '0018':'大型楼宇附近施工、装卸区。',
 '0019':'高层楼宇附近转弯、树荫街道。',
 '0023':'办公楼沿线道路、树木。',
 '0029':'建筑之间的信号灯路口。',
 '0030':'前视主要是树木和开敞路口，后视为楼宇街道；保留混合类。',
 '0031':'前视绿化/施工和建筑边缘，后视高层街道；保留混合类。',
 '0041':'大型建筑附近路口；后视较开敞，整体仍处于建成街道。',
 '0043':'高层建筑之间的繁忙路口。',
 '0045':'楼宇间停车通道与天桥。',
 '0046':'高层建筑间路口，施工围挡。',
 '0047':'高层办公楼、树荫与路口。',
 '0048':'树荫施工道路，背景和后视有办公楼；不推断郊区。',
 '0052':'各视图以树木绿地、道路和停靠车为主；不推断郊区。',
 '0060':'办公楼沿线树荫路口。',
 '0061':'大型办公建筑旁施工道路。',
 '0062':'多层砖石建筑、连廊和街道。',
 '0064':'停车场、仓储式建筑和开敞服务道路。',
 '0065':'中层建筑沿线街道。',
 '0066':'楼宇、施工与街道，非乡村证据。',
 '0067':'楼宇沿线施工道路。',
 '0068':'中层建筑与十字路口。',
 '0070':'中层建筑沿线街道；转弯后局部较开敞。',
 '0073':'多层建筑间路口，后视开敞；保留建成街道上下文。',
 '0103':'连续砖石楼宇街道。',
 '0133':'多层建筑之间的停车通道。',
 '0159':'高层办公建筑附近道路和施工区域。',
 '0220':'多层建筑间十字路口。',
 '0225':'宽阔交叉口、货车/集装箱和停车服务空间，建筑退让较大。',
 '0238':'连续城市楼宇之间的路口。',
 '0246':'砖石多层楼宇沿线街道。',
 '0345':'高层办公楼旁施工道路。',
 '0356':'办公楼、施工车辆与道路。',
 '0395':'多层建筑沿线街道；历史单人体组已从统一数据中排除。',
 '0398':'密集楼宇和拥堵街道。',
 '0450':'建筑沿线街道/停车区域；镜头雨滴、积水反光，描述明确 Rain。',
 '0465':'大型建筑路口；湿地反光和雨滴，描述明确 Rain。',
 '0504':'建筑、桥下空间和路口。',
 '0592':'建筑沿线路口；湿地反光和雨滴，描述明确 Rain。',
 '0637':'多层建筑路口；明显雨滴和积水，描述明确 Rain。',
 '0710':'多层建筑沿线街道。',
 '0741':'开敞停车服务道路、路边车辆；远处有建筑，不能判为郊区。',
 '0816':'工业服务道路、仓库与停车区域；雨滴/湿地，描述明确 Rain。',
 '1081':'夜间路灯与黑暗天空，湿地/雨滴；道路周边建筑密度无法可靠判断。',
}


def main():
    evidence = read_json(OUT / 'review_selection.json')
    data = (ROOT / 'data/driveharm_unified/current').resolve()
    assert sha(data / 'RELEASE.json') == evidence['dataset_release_sha256']
    definitions = {
      'label_unit':'Scene-level reviewed context. All cameras/exposures/reconstruction/edit versions inherit one combination, not independent per-frame weather measurements.',
      'light':{'day':'All four selected real GT views show ambient daylight; includes overcast.',
               'night':'Dark sky/ambient night and artificial lighting, supported by official description.',
               'unknown':'Insufficient or conflicting evidence.'},
      'weather':{'rain_reported':'Official scene description explicitly says rain; selected GT views corroborate wet road/droplets. Not a per-exposure rain sensor.',
                 'weather_unverified':'No reliable precipitation annotation. Does not mean sunny, dry, or no rain.',
                 'fog_reported':'Requires explicit source evidence plus visual review; no supported scene in this release.'},
      'road_context':{'building_lined_street':'Road/intersection/parking access in built surroundings with visible nearby multi-storey building frontage; trees/construction are allowed.',
                      'open_industrial_service':'Predominantly open parking, industrial/service road or broad logistics intersection. Not a suburban geographical label.',
                      'vegetated_low_frontage':'Selected views predominantly green verges/low building frontage. Does not establish suburban status.',
                      'mixed_vegetation_built':'Selected views disagree between vegetated/open and building-lined context.',
                      'unresolved_at_night':'Night evidence insufficient to classify surrounding built density.'},
      'review_scope':'All 51 scenes, 204 selected GT images, reviewed by the assistant. No claim of independent human annotation or full-frame-by-frame verification.',
      'geographical_urban_suburban':'Not available: no authoritative settlement-density labels or audited GIS boundary. Do not replace with city name.',
      'exclusive_rule':'Exactly one light + one weather + one road_context combination per scene; unknown/mixed is an explicit class.',
      'selection_support':'At least 4 distinct paired-pool logs total and at least 2 validation plus 2 test logs per class; otherwise descriptive and predeclared fallback.',
      'historical_exposure':'Main six-timestep results were already viewed. This is a new exploratory, score-independent classification, not a newly blind confirmatory holdout.'}
    labels = []
    for s in evidence['scenes']:
        name = s['scene']; night = name == 'scene-1081'
        light = 'night' if night else 'day'
        weather = 'rain_reported' if 'rain' in s['description'].lower() else 'weather_unverified'
        context = ('unresolved_at_night' if night else 'open_industrial_service' if name in OPEN else
                   'vegetated_low_frontage' if name in GREEN else 'mixed_vegetation_built' if name in MIXED else 'building_lined_street')
        labels.append({'scene':name, 'log_token':s['log_token'], 'light':light, 'weather':weather,
                       'road_context':context, 'class_id':'__'.join((light, weather, context)),
                       'evidence':NOTES[name.removeprefix('scene-')], 'examples':s['examples'],
                       'official_description':s['description']})
    assert len(labels) == len(NOTES) == 51
    result = {'status':'preliminary_visual_inventory_not_adopted_taxonomy', 'definitions':definitions, 'labels':labels,
              'evidence_selection_sha256':sha(OUT/'review_selection.json'),
              'evidence_sheets_sha256':{p.name:sha(p) for p in sorted(OUT.glob('scene_evidence_*.jpg'))},
              'source_sha256':sha(__file__), 'dataset_release_sha256':evidence['dataset_release_sha256']}
    assert len(result['evidence_sheets_sha256']) == 7
    path=OUT/'preliminary_visual_labels.json'
    if path.exists():assert read_json(path)==result
    else:save_json(path,result)
    counts=defaultdict(lambda:{'scenes':[],'logs':set()})
    for r in labels:
        counts[r['class_id']]['scenes'].append(r['scene']);counts[r['class_id']]['logs'].add(r['log_token'])
    print('PRELIMINARY_VISUAL_INVENTORY_SAVED', {k:(len(v['scenes']),len(v['logs'])) for k,v in counts.items()},flush=True)


if __name__=='__main__':main()
