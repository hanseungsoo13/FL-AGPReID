#!/usr/bin/env python3
"""Compare resumed local models to their actual round-start global teacher."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from fastreid.data.common import CommDataset
from fastreid.data.build import fast_batch_collator
from fastreid.data.transforms import build_transforms
from fastreid.federated.data import load_data
from fastreid.federated.training import make_cfg
from fastreid.modeling import build_model
from tools.cargo_feature_space_analysis import protocol_rows, summarize_records
from tools.cargo_layer_parameter_mixing import bootstrap
from tools.cargo_proto_layer_drift import feature_drifts, identity_balanced_drift_compare, save_json


def extract(name, model, ref, items, cfg, batch, out):
    n=len(items); dim=cfg.MODEL.BACKBONE.FEAT_DIM; layers=len(model.backbone.blocks)
    fpath=out/(name+'_local.tmp'); f=np.memmap(str(fpath),dtype='float32',mode='w+',shape=(layers,n,dim))
    hpath=out/(name+'_split.tmp') if ref is not None else None
    h=np.memmap(str(hpath),dtype='float32',mode='w+',shape=(layers,n,dim)) if ref is not None else None
    cls=np.empty((layers,n),np.float32) if ref is not None else None
    patch=np.empty((layers,n),np.float32) if ref is not None else None
    suffix_cls=np.empty((6,n),np.float32) if ref is not None else None
    suffix_patch=np.empty((6,n),np.float32) if ref is not None else None
    local_out=[]; global_out=[]
    handles=[b.register_forward_hook(lambda m,i,o: local_out.append(o.detach())) for b in model.backbone.blocks]
    if ref is not None: handles += [b.register_forward_hook(lambda m,i,o: global_out.append(o.detach())) for b in ref.backbone.blocks]
    ds=CommDataset(items,build_transforms(cfg,is_train=False),relabel=False)
    loader=DataLoader(ds,batch_size=batch,num_workers=cfg.DATALOADER.NUM_WORKERS,collate_fn=fast_batch_collator)
    offset=0
    with torch.no_grad():
        for entry in loader:
            x=entry['images'].to(model.device); x=(x-model.pixel_mean)/model.pixel_std
            local_out.clear(); global_out.clear()
            final=model.backbone(x).flatten(1)
            local_tokens=list(local_out)
            if ref is not None: ref.backbone(x)
            if len(local_tokens)!=layers or (ref is not None and len(global_out)!=layers): raise ValueError('Unexpected block count')
            sl=slice(offset,offset+len(x))
            for li in range(layers):
                z=final if li==layers-1 else local_tokens[li][:,0]
                f[li,sl]=F.normalize(z.float(),dim=1).cpu().numpy()
                if ref is not None:
                    c,p=feature_drifts(global_out[li],local_tokens[li]); cls[li,sl]=c.cpu().numpy(); patch[li,sl]=p.cpu().numpy()
                    if li<6: h[li,sl]=F.normalize(global_out[li][:,0].float(),dim=1).cpu().numpy()
            if ref is not None:
                # Full CLS+patch token sequence produced by the same global L6 for both paths.
                z=global_out[5].clone()
                for li in range(6,layers):
                    z=model.backbone.blocks[li](z)
                    c,p=feature_drifts(global_out[li],z);suffix_cls[li-6,sl]=c.cpu().numpy();suffix_patch[li-6,sl]=p.cpu().numpy()
                    embed=model.backbone.norm(z)[:,0] if li==layers-1 else z[:,0]
                    h[li,sl]=F.normalize(embed.float(),dim=1).cpu().numpy()
            offset+=len(x)
            if offset%(batch*100)<len(x): print('{} extracted {}/{}'.format(name,offset,n),flush=True)
    for handle in handles: handle.remove()
    f.flush()
    if h is not None:
        h.flush();np.savez_compressed(str(out/(name+'_drift.npz')),cls=cls,patch=patch,suffix_cls=suffix_cls,suffix_patch=suffix_patch)
    return f,fpath,h,hpath,(cls,patch,suffix_cls,suffix_patch)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config-file',required=True);args=p.parse_args()
    cfg=yaml.safe_load(Path(args.config_file).read_text());out=Path(cfg['OUTPUT']);out.mkdir(parents=True,exist_ok=False)
    (out/'config.yml').write_text(Path(args.config_file).read_text())
    train,q,g=load_data({'DATASET':cfg['DATASET'],'DATA_ROOT':cfg['DATA_ROOT']});items=list({x[0]:x for x in q+g}.values());idx={x[0]:i for i,x in enumerate(items)}
    qi=np.array([idx[x[0]] for x in q]);gi=np.array([idx[x[0]] for x in g]);ids=np.array([x[1] for x in items]);views=np.array([x[3] for x in items])
    if {x[1] for x in train}&set(ids):raise ValueError('Train/test overlap')
    result={'config':cfg,'drift_definition':'mean cosine distance of matching token outputs, round-start global vs resumed local, on identical eval images; block outputs before final norm', 'controlled_suffix':'full global L6 CLS+patch token sequence fed to both global and local L7–12; block outputs compared before final norm', 'margin_definition':'nearest cross-view positive cosine similarity minus nearest negative cosine similarity, AG and GA equally weighted; L12 uses model final norm', 'caveat':'Freshly resumed round 21 from round 20; original RNG/sampler states were not saved. Single seed, held-out test images, exploratory analysis.', 'image_count':len(items),'query_count':len(q),'gallery_count':len(g),'cases':{},'comparisons':{}}
    records={}; drifts={}
    for method,settings in cfg['METHODS'].items():
        start=torch.load(settings['START_CHECKPOINT'],map_location='cpu'); end=torch.load(settings['LOCAL_CHECKPOINT'],map_location='cpu')
        if start['round']!=20 or end['round']!=21 or set(end['clients'])!={'Aerial','Ground'}:raise ValueError('Unexpected checkpoint round or clients')
        if Path(end['settings']['RESUME_CHECKPOINT']).resolve()!=Path(settings['START_CHECKPOINT']).resolve():raise ValueError('Local model did not resume from selected global')
        s=dict(end['settings']);s['DEVICE']=cfg['DEVICE'];s['WORKERS']=cfg['WORKERS'];mcfg=make_cfg(s,end['clients']['Aerial']['heads.weight'].shape[0],False)
        ref=build_model(mcfg);ref.backbone.load_state_dict(start['global_backbone']);ref.eval()
        result['cases'][method]={'start_checkpoint':settings['START_CHECKPOINT'],'local_checkpoint':settings['LOCAL_CHECKPOINT'],'models':{}}
        for name in ('global','Aerial_local','Ground_local'):
            if name=='global':model=ref;reference=None
            else:
                state={k[len('backbone.'):]:v for k,v in end['clients'][name.split('_')[0]].items() if k.startswith('backbone.')}
                model=build_model(mcfg);model.backbone.load_state_dict(state);model.eval();reference=ref
            tag=method+'_'+name; print('Extracting '+tag,flush=True)
            f,fp,h,hp,d=extract(tag,model,reference,items,mcfg,cfg['BATCH_SIZE'],out)
            variants=[('full',f)]+([('global_prefix_local_suffix',h)] if h is not None else [])
            entry={}
            for variant,features in variants:
                entry[variant]={}; records[(method,name,variant)]={}
                for li in range(12):
                    if variant!='full' and li<6:continue
                    rec={};metrics={}
                    for a,b,label in [('Aerial','Ground','AG'),('Ground','Aerial','GA')]:
                        rec[label]=protocol_rows(q,features[li,qi],g,features[li,gi],a,b,model.device);metrics[label]=summarize_records(rec[label])
                    records[(method,name,variant)][li]=rec
                    val={'cross_rank1_margin':float(np.mean([metrics[k]['rank1_margin']['mean'] for k in ('AG','GA')])), 'cross_map':float(np.mean([metrics[k]['mAP']['mean'] for k in ('AG','GA')])), 'protocols':metrics}
                    if reference is not None:
                        j=li if variant=='full' else li-6; c,patch=(d[0],d[1]) if variant=='full' else (d[2],d[3])
                        val['drift']={group:{'cls':float(c[j,views==group].mean()),'patch':float(patch[j,views==group].mean()),'n':int((views==group).sum())} for group in ('Aerial','Ground')}
                    entry[variant][str(li+1)]=val
                    print('{} {} L{} margin={:.5f} map={:.4f}'.format(tag,variant,li+1,val['cross_rank1_margin'],val['cross_map']),flush=True)
            result['cases'][method]['models'][name]=entry;save_json(out/'results.json',result)
            if reference is not None:drifts[(method,name)]=d
            del f,h;fp.unlink()
            if hp is not None:hp.unlink()
            if reference is not None:del model
        del ref,start,end
    if set(cfg['METHODS']) >= {'prototype','early_prototype'}:
        for name in ('Aerial_local','Ground_local'):
            comp={}
            for li in range(12):
                a=records[('prototype',name,'full')][li];b=records[('early_prototype',name,'full')][li]
                v={'cross_margin':bootstrap(a,b,('AG','GA'),'rank1_margin',cfg['BOOTSTRAP_DRAWS'],cfg['SEED'])}
                v['drift']={kind:{group:identity_balanced_drift_compare(drifts[('prototype',name)][j][li],drifts[('early_prototype',name)][j][li],ids,views,group,cfg['BOOTSTRAP_DRAWS'],cfg['SEED']) for group in ('Aerial','Ground')} for j,kind in enumerate(('cls','patch'))}
                if li>=6:
                    a=records[('prototype',name,'global_prefix_local_suffix')][li];b=records[('early_prototype',name,'global_prefix_local_suffix')][li]
                    v['controlled_suffix_margin']=bootstrap(a,b,('AG','GA'),'rank1_margin',cfg['BOOTSTRAP_DRAWS'],cfg['SEED'])
                    v['controlled_suffix_drift']={kind:{group:identity_balanced_drift_compare(drifts[('prototype',name)][j][li-6],drifts[('early_prototype',name)][j][li-6],ids,views,group,cfg['BOOTSTRAP_DRAWS'],cfg['SEED']) for group in ('Aerial','Ground')} for j,kind in ((2,'cls'),(3,'patch'))}
                comp[str(li+1)]=v
            result['comparisons'][name]=comp;save_json(out/'results.json',result)
    print('Analysis complete',flush=True)
if __name__=='__main__':main()
