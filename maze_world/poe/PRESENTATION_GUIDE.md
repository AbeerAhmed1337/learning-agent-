# PoE Maze World: Presentation Guide

Yeh guide PoE ka idea, implementation, evaluation aur saved figures ko samjhane ke liye hai. Figures ko presentation mein isi order mein dikhana behtar rahega.

## 1. PoE kya hai?

**PoE** ka full form **Product of Experts** hai. Is project mein alag expert functions player, patrol aur chaser ki aglay position ke baare mein predictions dete hain. Framework in experts ki predictions ko fitted weights ke saath combine karta hai; intuitively, jis cell ko zyada/strong experts support karein, woh combined distribution mein zyada likely hota hai.

Hamare implementation mein:

- Expert rules Python functions hain; woh LLM se offline generate hue, gameplay ke waqt LLM/API call nahi hoti.
- Training transitions se expert weights fit hote hain. PoE simulator in fitted weights aur local cell support se har object ki position distribution banata hai.
- Planner har available action ko check karta hai. Player ke liye MAP cell leta hai; guards ke liye har action par `K=8` joint future samples draw karta hai. Position rules aur learned reward head se futures score hote hain, phir planner best-scoring action chunta hai.
- Project attribution ke mutabiq expert-generation model GPT 6 Luna tha. Yeh user-provided attribution hai; original chat metadata se independently verify nahi hua.

**Farq / nateeja:** PoE ne humein interpretable, modular world model aur us par chalne wala planner diya. Player aur patrol ki prediction achhi rahi aur kam training examples par measured performance jaldi plateau hui. Chaser ki prediction aur multi-step stability kamzor nikli. End-to-end game success mein PoE ne MLP ko clearly beat nahi kiya, aur Q-learning se neeche raha.

## 2. Figures kaise samjhein?

### Figure 1 — Architecture

![PoE architecture](./results/step4_architecture.png)

- **Upar: offline fitting.** Training transitions, expert functions aur reward head se model tayyar hota hai. LLM ka kaam candidate rules likhna hai; woh runtime loop ka hissa nahi.
- **Neeche: runtime.** Current state se paanch actions try hote hain; PoE predictions aur sampled futures ko reward/outcome ke zariye score karke action select hota hai.
- Is diagram mein guard positions PoE distributions se sample hoti hain; PoE guard prediction ke liye `env.clone()` use nahi karta.

**Bolne ke liye:** “Pehle humne expert rules aur unke weights fit kiye. Game ke waqt planner in learned predictions se mumkin futures score karke action choose karta hai.”

### Figure 2 — Evaluation map

![Evaluation map](./results/poe_evaluation_map.png)

Yeh chaar alag sawalon ko dikhata hai:

1. **One-step prediction:** ek observed state aur action ke baad agla state kitna sahi predict hota hai?
2. **Sample efficiency:** kam training transitions par model ki prediction kaisi hai?
3. **Multi-step rollout:** apni predictions ko aglay steps mein dobara use karne par accuracy kaise badalti hai?
4. **Planner performance:** poora game khelte waqt agent kitni baar jeetta hai?

One-step accuracy akeli task success nahi batati; isi liye prediction evaluation ke saath planner evaluation bhi zaroori hai.

### Figure 3 — Multi-step accuracy

![Multi-step accuracy](./results/step3_multistep_accuracy.png)

Har panel ek object (player, patrol, chaser) hai. X-axis steps ahead `k`, aur Y-axis exact-set accuracy hai. Curve neeche aaye to zyada door ki prediction kam reliable ho rahi hai.

- Player ki prediction horizon ke saath stable rahi.
- Patrol ki accuracy dheere dheere kam hui.
- Chaser ke liye PoE `k=1` par lagbhag **73.2%**, `k=5` par **16.0%**, aur `k=10` par **11.1%** raha.
- MLP reference ke chaser scores inhi horizons par lagbhag **99.6%, 94.1%, 88.9%** the.

**Zaroori caveat:** decoding identical nahi hai. MLP top-k ke liye true occupied-cell count jaanta hai; PoE har object ka apna MAP cell leta hai. Isay perfectly apples-to-apples comparison na kahein. Rollout recorded actions par hai, learned planner actions par nahi.

### Figure 4 — Planner success comparison

![Overall planner success](./results/step4_success_comparison.png)

Har bar agent ki teen levels par combined episode success rate hai. Do rang/shades do held-out seed ranges dikhate hain: `10,000–10,099` aur `13,000–13,099`. Har range mein har level ke 100 episodes hain, yaani har agent ke liye 300 episodes per range.

| Agent | Seeds 10,000–10,099 | Seeds 13,000–13,099 |
|---|---:|---:|
| PoE planner | 85.7% | 83.3% |
| Planner-augmented MLP | 86.0% | 86.7% |
| True-dynamics planner | 93.0% | 92.7% |
| A* | 67.3% | 65.7% |
| Q-learning | 97.0% | 94.3% |

Paired success tests mein PoE vs MLP ka farq statistically significant nahi tha (p=1.000 aur p=0.253). Dono test ranges mein PoE, true-dynamics planner aur Q-learning se significantly neeche tha.

### Figure 5 — Planner tuning heatmap

![Planner tuning heatmap](./results/step4_tuning_heatmap.png)

Har cell ek parameter combination hai: horizontal axis `beta`, vertical axis `alpha_c`. Left panel validation success, right panel mean return dikhata hai. `alpha=0.05` fixed tha. Red box selected configuration **alpha=0.05, beta=0.5, alpha_c=0.1** ko mark karta hai.

Tuning validation seeds `12,000–12,029` par hui: 30 episodes per level. Chosen configuration ne validation par **90.0% success** aur **14.61 mean return** diya. Ek aur setting bhi 90% success tak pohanchi, lekin uska mean return kam tha; is liye tie-break rule ne selected setting ko chuna. Test seeds tuning ke liye use nahi hue.

## 3. Level-wise PoE vs Q-learning

Overall average kuch levels ka farq chhupa sakta hai, is liye level-wise success bhi report karein. Neeche “combined” dono test ranges ke 200 episodes per level ka average hai.

| Level | PoE: 10k / 13k | PoE combined | Q-learning: 10k / 13k | Q combined | PoE − Q |
|---|---:|---:|---:|---:|---:|
| 1 | 93% / 92% | 92.5% | 100% / 100% | 100% | −7.5 percentage points |
| 2 | 89% / 89% | 89% | 98% / 96% | 97% | −8 percentage points |
| 3 | 75% / 69% | 72% | 93% / 87% | 90% | −18 percentage points |

**Interpretation:** Level 1 aur 2 par PoE-Q gap chhota tha; Level 3 par gap zyada tha. PoE ka combined success 84.5%, Q-learning ka 95.7% tha.

**Comparison caveat:** Q-learning result mein har level ka apna best Q-agent use hua, validation seeds `5,000–5,029` par select kiya gaya—ek hi Q-agent teeno levels par nahi. Saved report mein level keys `0, 1, 2` hain; yahan unhein human-readable Level 1, 2, 3 likha hai. Level-wise numbers descriptive success rates hain; unke liye alag significance claim yahan nahi kiya ja raha.

## 4. Baqi prediction evidence

### One-step held-out prediction

Standard held-out set mein 52,517 transitions the. Base/local PoE exact-set scores:

| Object | PoE | MLP reference |
|---|---:|---:|
| Player | 100.0% | 99.98% |
| Patrol | 96.44% | 96.67% |
| Chaser | 73.20% | 99.57% |

Patrol ki stochastic movement ke liye PoE likelihood aur route calibration bhi measure hue. PoE NLL aur MLP ke scores ko direct likelihood comparison na samjhein; yeh metrics alag hain. MLP exact-set metric ko true occupied-cell count diya gaya tha.

Standard held-out set par PoE NLL player/patrol/chaser ke liye `0.00000046 / 0.1118 / 0.4581` tha (NLL mein lower behtar). Patrol ke route-follow ki observed rate `0.8732` thi; model ki mean route-cell probability PoE ke liye `0.8265`, MLP ke liye `0.8476` thi.

### Sample efficiency

Maujooda [sample-efficiency plot](./results/step3_sample_efficiency.png) 100, 1,000, 10,000 aur 479,036 training transitions par comparison karta hai.

| Training transitions | MLP: player / patrol / chaser | PoE: player / patrol / chaser |
|---:|---:|---:|
| 100 | 0.0741 / 0.0619 / 0.7876 | 1.0000 / 0.9644 / 0.7320 |
| 1,000 | 0.0740 / 0.0664 / 0.7876 | 1.0000 / 0.9644 / 0.7320 |
| 10,000 | 0.2870 / 0.6212 / 0.8412 | 1.0000 / 0.9644 / 0.7320 |
| 479,036 | 0.9998 / 0.9667 / 0.9957 | 1.0000 / 0.9644 / 0.7320 |

Yeh ek deterministic nested subset sequence aur ek run hai—dusre expert pools ya random subsets par robustness ka proof nahi.

Movement phases ka supporting plot: [movement phase rates](./results/movement_phase_rates.png). Yeh training transitions mein observed movement patterns dikhata hai; pattern apne aap causal explanation prove nahi karta.

## 5. Presentation ke liye short summary

> “Humne Product of Experts par mabni modular world model implement kiya. Iske experts player, patrol aur chaser ki movement predict karte hain; fitted predictions ko depth-1 planner actions score karne ke liye use karta hai. PoE player aur patrol par strong aur tested sample sizes mein data-efficient raha, lekin chaser ki multi-step prediction weak thi. Held-out game tests mein PoE planner MLP planner ke kareeb tha, magar Q-learning se neeche—khaas taur par Level 3 par. Is liye result PoE ki feasibility aur limitations dono dikhata hai; yeh claim nahi ke PoE har baseline se behtar hai.”

## 6. Reproduction and source reports

From `maze_world/`, regenerate the five presentation figures with:

```powershell
python -m poe.make_presentation_figures
```

PNG figures ke saath same-name SVG vector files bhi `results/` mein hain. Figure generation script: [make_presentation_figures.py](./make_presentation_figures.py).

Main reports: [Step 3 multi-step metrics](./results/step3_multistep_metrics.json), [Step 4 tuning](./results/step4_tuning.json), [10k evaluation](./results/step4_eval_10000.json), aur [13k evaluation](./results/step4_eval_13000.json). Project plan aur remaining work: [PLAN.md](./PLAN.md).

## 7. Limitations / kya abhi complete nahi

- Sample-efficiency experiment ek subset sequence aur ek run hai.
- Multi-step comparison mein MLP aur PoE decoding methods mukhtalif hain; PoE rollout one fitted expert pool par hai.
- Planner evaluation ek fitted expert pool aur ek PoE sampling seed use karta hai; repeated fits/seeds ki variability estimate nahi hui.
- Step 5 ka larger-map generalization experiment abhi nahi hua.
- Figures aur yeh guide ready hain; slides, viewer agent aur final report/AI-use disclosure abhi baqi hain.
- Expert-generation model ka naam user-reported attribution hai, original chat metadata se independently verified nahi.
