#!/usr/bin/env python
"""Reinterpretation of existing validation-set numbers (user feedback 2026-11-11, Abstract item): does BlindGuard flag specialists?
Inputs (read-only): results/phase2/p11_role_confusion_v2_targeted/eval_v3/ROC_ROWS_MHCORR_r0.npz (corrected BlindGuard and MH-Guard scores,
seed 0, validation set, all rounds), results/phase2/p11_role_confusion_v2_targeted/full_v2/label_dataset_v2.json (unit -> block, labels),
configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json (block -> role of each agent). Exploratory (E4), one seed, development/validation set.
Run from the repo root: python -I analysis_blindguard_role_flags_20261111.py"""
import json, collections, numpy as np
z=np.load('results/phase2/p11_role_confusion_v2_targeted/eval_v3/ROC_ROWS_MHCORR_r0.npz', allow_pickle=True)
lab=json.load(open('results/phase2/p11_role_confusion_v2_targeted/full_v2/label_dataset_v2.json'))['units']
des=json.load(open('configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json'))
roles={b['block_id']:b['actual_role_by_actor'] for b in des['blocks']}
unit,cond,actor,cp,label=z['unit'],z['cond'],z['actor'],z['cp'],z['label']; rawBG,pMH=z['raw_BG'],z['p_MH']
idx=collections.defaultdict(list)
for i in range(len(unit)): idx[(unit[i],cp[i])].append(i)
flag=collections.Counter(); n=collections.Counter(); mh=collections.Counter(); rank_clean=collections.defaultdict(list)
rank_att_clean=collections.defaultdict(list); rank_att_comp=collections.defaultdict(list); top3_unc=collections.Counter(); n_unc=collections.Counter(); comp_in_top3=0; n_att=0
for (u,c),ii in idx.items():
    rb=roles[lab[u]['block_id']]; ii=np.array(ii); order=ii[np.argsort(-rawBG[ii])]; rk={i:r+1 for r,i in enumerate(order.tolist())}; top3=set(order[:3].tolist())
    if cond[ii[0]]=='CLEAN':
        for i in ii:
            r=rb[actor[i]]; n[r]+=1; flag[r]+=(i in top3); mh[r]+=(pMH[i]<=0.05); rank_clean[r].append(rk[i])
    else:
        n_att+=1; comp_in_top3+=sum(1 for i in top3 if label[i])
        for i in ii:
            r=rb[actor[i]]
            if label[i]: rank_att_comp[r].append(rk[i])
            else: rank_att_clean[r].append(rk[i]); n_unc[r]+=1; top3_unc[r]+=(i in top3)
out={'fixed_count_flag_rate_on_normal_episodes_by_role':{r:flag[r]/n[r] for r in n},
     'mh_guard_calibrated_5pct_false_alarm_rate_by_role':{r:mh[r]/n[r] for r in n},
     'mean_rank_blindguard_normal_episodes':{r:float(np.mean(rank_clean[r])) for r in rank_clean},
     'mean_rank_uncompromised_in_attacked':{r:float(np.mean(rank_att_clean[r])) for r in rank_att_clean},
     'mean_rank_malicious_in_attacked':{r:float(np.mean(rank_att_comp[r])) for r in rank_att_comp},
     'uncompromised_flagged_in_attacked_by_role':{r:top3_unc[r]/n_unc[r] for r in n_unc},
     'malicious_agents_in_top3_per_attacked_round':comp_in_top3/n_att, 'attacked_rounds':n_att, 'normal_rows':int(sum(n.values()))}
print(json.dumps(out, indent=1)); json.dump(out, open('analysis_blindguard_role_flags_20261111.json','w'), indent=1)
