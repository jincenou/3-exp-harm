"""Read-only nuScenes attribute feasibility audit; no metric access or class assignment."""
import bisect
from collections import Counter, defaultdict
import gc
import inspect
import math
import re
import sys
import numpy as np
import shapely
from shapely.geometry import Point
from shapely.strtree import STRtree
from nuscenes.map_expansion.map_api import NuScenesMap
from .common import ROOT, Path, lines, read_json, save_json, sha
from .merge_data import write_rows

BASE=Path('/mnt/public_data/nuScenes')
META=BASE/'v1.0-trainval'
OUT=ROOT/'runs/scene_type_512x288_20261205/research'
WORDS={'night':r'\bnight\b','rain':r'\brain(?:y|ing)?\b','fog':r'\bfog(?:gy)?\b|\bmist(?:y)?\b',
       'snow':r'\bsnow(?:y|ing)?\b','residential':r'\bresidential\b','highway':r'\bhighway\b',
       'construction':r'\bconstruction\b','intersection':r'\bintersection\b','parking':r'\bparking\b|\bcar park\b'}


def describe(rs,logs):
    result={'scenes':len(rs),'logs':len({r['log_token'] for r in rs}),
            'location_scenes':dict(Counter(logs[r['log_token']]['location'] for r in rs)),
            'location_logs':{},'description_mentions':{}}
    for loc in result['location_scenes']:
        result['location_logs'][loc]=len({r['log_token'] for r in rs if logs[r['log_token']]['location']==loc})
    for name,pattern in WORDS.items():
        subset=[r for r in rs if re.search(pattern,r['description'],re.I)]
        result['description_mentions'][name]={'scenes':len(subset),'logs':len({r['log_token'] for r in subset}),
                                              'scene_names':[r['name'] for r in subset]}
    return result


def quantiles(values):
    v=[x for x in values if x is not None and np.isfinite(x)]
    return {'n':len(v),'min_p25_median_p75_max':np.percentile(v,[0,25,50,75,100]).tolist()} if v else {'n':0}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data=(ROOT/'data/driveharm_unified/current').resolve()
    canonical=lines(data/'metadata/exposures.jsonl')
    physical={r['sample_data_token']:r for r in canonical}
    scenes=read_json(META/'scene.json');logs={r['token']:r for r in read_json(META/'log.json')}
    names={r['scene'] for r in canonical};selected=[r for r in scenes if r['name'] in names]
    scene_by_token={r['token']:r for r in selected};scene_by_name={r['name']:r for r in selected}
    summary={'status':'attribute_inventory_only_no_taxonomy_or_split','dataset_release_sha256':sha(data/'RELEASE.json'),
             'canonical_records':len(canonical),'physical_exposures':len(physical),
             'full_trainval':describe(scenes,logs),'our_release':describe(selected,logs),
             'code_sha256':sha(__file__),'python':sys.version,'numpy':np.__version__,'shapely':shapely.__version__,
             'map_api_sha256':sha(inspect.getfile(NuScenesMap)),
             'rules':{'map_point':'Actual camera exposure ego_pose xy, polygon contains; preserve every membership and conflict.',
                      'traffic':'Nearest official 2Hz sample within the same scene, accepted if time gap <=300000us; original GT-object center distance <=30m/50m from exposure ego pose. Not camera-visible counts.',
                      'motion':'Backward difference using immediate previous same-sensor sample_data and ego_pose, gap<=250000us. First scene exposure has no motion estimate.',
                      'captions':'Positive regex mentions only. Unmentioned != absent. No score features, model outputs or FID/DINO values accessed.'}}
    sources=[META/f'{n}.json' for n in ['scene','log','sample_data','sample','ego_pose','sample_annotation','instance','category','attribute','visibility']]
    samples={r['token']:r for r in read_json(META/'sample.json') if r['scene_token'] in scene_by_token}
    by_scene=defaultdict(list)
    for s in samples.values():by_scene[s['scene_token']].append(s)
    for rs in by_scene.values():rs.sort(key=lambda r:r['timestamp'])
    print('AUDIT_LOADING_SAMPLE_DATA',flush=True)
    raw=read_json(META/'sample_data.json');current={r['token']:r for r in raw if r['token'] in physical}
    assert set(current)==set(physical),('missing original sample_data',len(set(physical)-set(current)))
    previous_tokens={r['prev'] for r in current.values() if r['prev']}
    previous={r['token']:r for r in raw if r['token'] in previous_tokens}
    del raw;gc.collect()
    pose_tokens={r['ego_pose_token'] for r in [*current.values(),*previous.values()]}
    print('AUDIT_LOADING_EGO_POSES',flush=True)
    raw=read_json(META/'ego_pose.json');poses={r['token']:r for r in raw if r['token'] in pose_tokens}
    del raw;gc.collect()
    categories={r['token']:r['name'] for r in read_json(META/'category.json')}
    instances={r['token']:categories[r['category_token']] for r in read_json(META/'instance.json')}
    attributes={r['token']:r['name'] for r in read_json(META/'attribute.json')}
    print('AUDIT_LOADING_2HZ_ANNOTATIONS',flush=True)
    raw=read_json(META/'sample_annotation.json');annotations=defaultdict(list)
    for r in raw:
        if r['sample_token'] in samples:annotations[r['sample_token']].append(r)
    del raw;gc.collect()
    maps={};trees={};map_rows={}
    for location in summary['our_release']['location_scenes']:
        m=NuScenesMap(str(BASE),location);maps[location]=m
        sources.append(Path(m.json_fname));trees[location]={};map_rows[location]={}
        for layer in ['road_segment','carpark_area','ped_crossing']:
            records=getattr(m,layer);map_rows[location][layer]=records
            trees[location][layer]=STRtree([m.extract_polygon(r['polygon_token']) for r in records])
    summary['maps']={k:{'version':m.version,'road_segments':len(m.road_segment),
                          'intersection_segments':sum(r['is_intersection'] for r in m.road_segment),
                          'carpark_areas':len(m.carpark_area),'ped_crossings':len(m.ped_crossing)} for k,m in maps.items()}
    results=[];parity=0
    for idx,(token,row) in enumerate(sorted(physical.items())):
        sd=current[token];pose=poses[sd['ego_pose_token']];scene=scene_by_name[row['scene']]
        assert sd['timestamp']==row['timestamp_us'] and samples[sd['sample_token']]['scene_token']==scene['token']
        x,y=pose['translation'][:2];point=Point(x,y);location=logs[row['log_token']]['location']
        hit={layer:[map_rows[location][layer][int(i)] for i in tree.query(point,predicate='within')]
             for layer,tree in trees[location].items()}
        if idx%197==0:
            official=maps[location].layers_on_point(x,y,['road_segment','carpark_area','ped_crossing'])
            for layer in hit:assert bool(official[layer])==bool(hit[layer]),(token,layer)
            parity+=1
        road_flags={r['is_intersection'] for r in hit['road_segment']}
        role=('ambiguous_road_overlap' if len(road_flags)>1 else 'intersection' if True in road_flags else
              'nonintersection_road' if False in road_flags else 'carpark_only' if hit['carpark_area'] else 'unmapped')
        ss=by_scene[scene['token']];ts=[s['timestamp'] for s in ss];p=bisect.bisect_left(ts,sd['timestamp'])
        nearest=min(ss[max(0,p-1):min(len(ss),p+1)],key=lambda s:abs(s['timestamp']-sd['timestamp']))
        gap=abs(nearest['timestamp']-sd['timestamp']);traffic=None
        if gap<=300000:
            traffic={str(radius):{'vehicles':0,'moving_vehicles':0,'pedestrians':0,'cycles':0} for radius in (30,50)}
            for ann in annotations[nearest['token']]:
                cat=instances[ann['instance_token']];distance=math.hypot(ann['translation'][0]-x,ann['translation'][1]-y)
                att={attributes[t] for t in ann['attribute_tokens']}
                for radius in (30,50):
                    if distance>radius:continue
                    part=traffic[str(radius)]
                    part['vehicles']+=int(cat.startswith('vehicle.'))
                    part['moving_vehicles']+=int(cat.startswith('vehicle.') and 'vehicle.moving' in att)
                    part['pedestrians']+=int(cat.startswith('human.pedestrian.'))
                    part['cycles']+=int(cat in ('vehicle.bicycle','vehicle.motorcycle'))
        speed=None;yaw_rate=None
        old=previous.get(sd['prev'])
        if old and old['sample_token'] in samples and samples[old['sample_token']]['scene_token']==scene['token']:
            dt=(sd['timestamp']-old['timestamp'])/1e6
            if 0<dt<=.25:
                op=poses[old['ego_pose_token']]
                speed=math.hypot(x-op['translation'][0],y-op['translation'][1])/dt
                def yaw(q):
                    w,a,b,c=q;return math.atan2(2*(w*c+a*b),1-2*(b*b+c*c))
                angle=yaw(pose['rotation'])-yaw(op['rotation'])
                yaw_rate=math.degrees(math.atan2(math.sin(angle),math.cos(angle)))/dt
        results.append({'sample_data_token':token,'scene':row['scene'],'log_token':row['log_token'],
             'camera':row['camera'],'timestamp_us':sd['timestamp'],'location':location,'xy':[x,y],
             'map_membership':{k:[r['token'] for r in v] for k,v in hit.items()},'ego_map_state':role,
             'road_carpark_overlap':bool(hit['road_segment'] and hit['carpark_area']),
             'nearest_2hz_sample_token':nearest['token'],'nearest_annotation_gap_us':gap,
             'traffic_counts':traffic,'ego_speed_mps':speed,'ego_yaw_rate_deg_s':yaw_rate,
             'is_original_keyframe':sd['is_key_frame']})
        if (idx+1)%5000==0:print('AUDIT_EXPOSURES',idx+1,len(physical),flush=True)
    target=OUT/'exposure_context.jsonl';write_rows(target,results)
    summary['exposure_context_sha256']=sha(target)
    summary['map_api_parity_points']=parity
    summary['map_states']={}
    for role in sorted({r['ego_map_state'] for r in results}):
        rs=[r for r in results if r['ego_map_state']==role]
        summary['map_states'][role]={'exposures':len(rs),'scenes':len({r['scene'] for r in rs}),'logs':len({r['log_token'] for r in rs})}
    summary['road_carpark_overlap_exposures']=sum(r['road_carpark_overlap'] for r in results)
    summary['traffic_missing_exposures']=sum(r['traffic_counts'] is None for r in results)
    summary['annotation_gap_us']=quantiles([r['nearest_annotation_gap_us'] for r in results])
    summary['ego_speed_mps']=quantiles([r['ego_speed_mps'] for r in results])
    summary['abs_ego_yaw_rate_deg_s']=quantiles([abs(r['ego_yaw_rate_deg_s']) if r['ego_yaw_rate_deg_s'] is not None else None for r in results])
    summary['traffic_30m']={k:quantiles([r['traffic_counts']['30'][k] for r in results if r['traffic_counts']])
                            for k in ['vehicles','moving_vehicles','pedestrians','cycles']}
    scene_stats=[]
    for name in sorted(names):
        rs=[r for r in results if r['scene']==name]
        scene_stats.append({'scene':name,'log_token':rs[0]['log_token'],'location':rs[0]['location'],
              'physical_exposures':len(rs),'map_states':dict(Counter(r['ego_map_state'] for r in rs)),
              'traffic_30m_vehicles':quantiles([r['traffic_counts']['30']['vehicles'] for r in rs if r['traffic_counts']]),
              'ego_speed_mps':quantiles([r['ego_speed_mps'] for r in rs])})
    summary['scene_stats']=scene_stats
    summary['source_sha256']={str(p):sha(p) for p in sources}
    summary['limitations']=['Original 2Hz object labels are proxies for high-rate camera exposures, not new 12Hz ground truth.',
       'Counts are around ego across all directions, not per-camera visible counts; visibility annotation is object occlusion, not fog/weather visibility.',
       'Ego map position does not describe all image pixels or determine geographic urban/suburban status.',
       'Speed/yaw estimates use localization differences; no maneuver class thresholds have been fitted.',
       'This inventory does not change the main split or authorize result-dependent grouping.']
    save_json(OUT/'nuscenes_context_audit.json',summary)
    print('NUSCENES_CONTEXT_AUDIT_COMPLETE',summary['map_states'],flush=True)


if __name__=='__main__':main()
