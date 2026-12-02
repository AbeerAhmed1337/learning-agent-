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

### Step 5: zero-shot large-map generalization

PoE ke Step 3 weights aur Step 4 planner settings ko bina refit/retune kiye Big15, Big20 aur Big20x2 par test kiya. One-step data har map ke 60 uniform-random episodes se aaya (kul **32,766 transitions**). Planner comparison mein har map par 60 same seeds all agents ko diye gaye (kul **180 episodes per agent**).

| Map | Player top-1 | Patrol top-1 | Chaser top-1 | PoE planner success | True-dynamics | A* |
|---|---:|---:|---:|---:|---:|---:|
| Big15 | 100.0% | 95.4% | 74.6% | 48.3% | 100.0% | 88.3% |
| Big20 | 100.0% | 95.1% | 73.5% | 1.7% | 90.0% | 100.0% |
| Big20x2 | 100.0% | 95.4% | 73.6% | 0.0% | 90.0% | 100.0% |

**Seedhi interpretation:** PoE ki one-step predictions kaafi achhi tarah transfer hui, lekin woh long-horizon planning success ki guarantee nahi bani. PoE ka timeout rate Big15/Big20/Big20x2 par **33.3% / 81.7% / 83.3%** tha. Is liye is experiment ka nateeja “PoE large maps par kaamyaab generalize hua” nahi, balkeh “local predictions transfer hui, planner performance bohat kamzor rahi—khaas taur par 20x20 maps par” hai.

**Fair-comparison caveats:** learned reward MLP ka input 10x10 tak fixed hai, is liye large maps par uski jagah step-cost, wall-bump aur coin ke rules wala **non-PoE reward** use hua. MLP aur Q-learning yahan compare nahi kiye gaye: unke inputs/tables 10x10-specific hain. True-dynamics aur A* same planner seeds par references hain. Yeh ek expert pool, ek PoE sampling seed aur ek 60-seed batch hai; repeated-seed/model variability measure nahi hui. Full report: [Step 5 generalization results](./results/step5_generalization.json).

**Asal wajah ki post-hoc jaanch:** Neeche ke ablations ne wohi Step 5 planner seeds dobara use kiye. Yeh diagnosis ke liye hain, naya independent test nahi.

| Model | PoE settings (`.05, .5, .1`) | True-dynamics settings (`.05, 0, .05`) |
|---|---:|---:|
| PoE | 16.7% success | 52.2% success |
| True dynamics | 16.7% success | 93.3% success |

Is se pata chala ke original failure **sirf PoE model ki wajah se nahi**: true-dynamics model bhi PoE settings par 16.7% hi jeeta. PoE ke apne model mein, `beta=.5` rakh kar `alpha_c` ko `.1` se `.05` karne par success 16.7% se **88.9%** hui aur timeouts 66.1% se **6.7%** hue. `alpha_c` nearest coin tak distance ko penalize karta hai, is liye iska zyada weight agent ko coins ke peeche zyada kheench sakta hai; test par coin count bhi average 3.03 se 2.57 hua. Yeh strong clue hai ke 10x10 se aaya hua `.1` large maps ke liye zyada tha, lekin 88.9% ko confirmed improvement na kahein—same test seeds par diagnostic ki wajah se yeh independent result nahi.

**Chaser ko alag test kiya:** same `.05, 0, .05` settings par PoE success 52.2% tha. Sirf chaser ki predicted next positions ko exact game positions se replace karne par success **91.1%** hua; sirf patrol ko exact karne par **53.3%**. Is se chaser prediction PoE ki main model-side weakness lagti hai. Magar original failing settings (`.05, .5, .1`) mein exact chaser se success sirf 16.7% se **17.8%** hui; timeout 66.1% se **80.0%** ho gaya. Yani original failure ka main sabab planner ki coin-distance setting tha; chaser ko theek karna akela kaafi nahi. Chaser weakness alag se maujood hai aur better planner settings ke baad zyada dikhai deti hai.

Yeh oracle checks same seeds ko reuse karte hain aur future ground-truth positions dete hain—game mein deploy nahi ho sakte. Yeh sirf cause isolate karne ke diagnostic experiments hain, final performance claims nahi. Reports: [model/parameter ablation](./results/step5_ablation_diagnostic.json), [parameter components](./results/step5_parameter_component_diagnostic.json), [patrol/chaser oracle](./results/step5_guard_oracle_diagnostic.json), [original-settings chaser oracle](./results/step5_original_chaser_oracle_diagnostic.json). Aage improvement evaluate karne ke liye naye validation seeds/maps aur alag untouched final test rakhna hoga.

**Parameter-adapted follow-up (fresh seeds):** `alpha=.05, beta=.5, alpha_c=.05` ko seeds `76,000–76,059` par test kiya. PoE success Big15 **91.7%**, Big20 **85.0%**, Big20x2 **91.7%**—overall **89.4%**. True-dynamics overall 92.2%, A* 95.6%. PoE catches 5.0%, timeouts 5.6%; chaser one-step accuracy ab bhi lagbhag 73.5% thi, aur `batch02.py` change nahi hui.

Yeh pichle Step 5 ka **strict zero-shot result nahi**: parameters pichle diagnostic se choose hue aur map layouts pehle dekhe ja chuke thay, halaanke planner seeds aur random-transition seeds naye thay. Isay “same layouts par fresh-seed, parameter-adapted run” kahein—unseen-map generalization ka proof nahi. Result: [adapted parameter evaluation](./results/step5_adapted_params_seed76000.json). Reproduce from `maze_world/`:

```powershell
python -m poe.evaluate_generalization --episodes-per-map 60 --transition-seed 76000 --planner-seed-start 76000 --alpha 0.05 --beta 0.5 --alpha-c 0.05 --out poe\results\step5_adapted_params_seed76000_rerun.json
```

**Batch03 chaser follow-up (same known maps, new seeds):** `batch03.py` ke training-data-derived chaser experts ne large-map one-step prediction ko teeno maps par 99.5-99.9% tak pohanchaya; batch02 par yeh 73.6-74.0% thi. Player aur patrol scores unchanged rahe. Lekin same planner settings (`.05, .5, .05`) aur same 60 seeds per map par PoE success dono expert pools ke liye **Big15 98.3%, Big20 83.3%, Big20x2 85.0% (88.9% overall)** rahi. Batch02 aur batch03 ke tamam 180 paired episode outcomes same thay. Is run mein chaser prediction improve hui, game success nahi. Yeh ek fresh-seed comparison hai, unseen-layout test nahi; planner settings map-adapted hain.

| Map | Chaser top-1: batch02 | Chaser top-1: batch03 | PoE success: batch02 / batch03 |
|---|---:|---:|---:|
| Big15 | 74.0% | 99.5% | 98.3% / 98.3% |
| Big20 | 73.7% | 99.7% | 83.3% / 83.3% |
| Big20x2 | 73.6% | 99.9% | 85.0% / 85.0% |

Full paired reports: [batch02 baseline](./results/step5_batch02_adapted_seed79000.json) and [batch03 candidate](./results/step5_batch03_adapted_seed79000.json). Yeh result yeh nahi dikhata ke chaser prediction hamesha planner ke liye irrelevant hai—sirf itna ke in parameters aur is 60-seed batch mein accuracy gain se success-rate gain nahi hua.

## 5. Presentation ke liye short summary

> “Humne Product of Experts par mabni modular world model implement kiya. Iske experts player, patrol aur chaser ki movement predict karte hain; fitted predictions ko depth-1 planner actions score karne ke liye use karta hai. 10x10 par PoE planner MLP ke kareeb tha, magar Q-learning se neeche—khaas taur par Level 3 par. Strict zero-shot mein large maps par one-step predictions transfer hui lekin planner Big20 par 1.7% aur Big20x2 par 0% jeeta. Baad ke parameter-adapted run mein same map layouts ke fresh seeds par 89.4% overall success mila; yeh unseen-layout generalization ka proof nahi. Result PoE ki feasibility aur uski limitations dono dikhata hai.”

## 6. Reproduction and source reports

From `maze_world/`, regenerate the five presentation figures with:

```powershell
python -m poe.make_presentation_figures
```

PNG figures ke saath same-name SVG vector files bhi `results/` mein hain. Figure generation script: [make_presentation_figures.py](./make_presentation_figures.py).

Main reports: [Step 3 multi-step metrics](./results/step3_multistep_metrics.json), [Step 4 tuning](./results/step4_tuning.json), [10k evaluation](./results/step4_eval_10000.json), [13k evaluation](./results/step4_eval_13000.json), aur [Step 5 large-map generalization](./results/step5_generalization.json). Project plan aur remaining work: [PLAN.md](./PLAN.md).

## 7. Limitations / kya abhi complete nahi

- Sample-efficiency experiment ek subset sequence aur ek run hai.
- Multi-step comparison mein MLP aur PoE decoding methods mukhtalif hain; PoE rollout one fitted expert pool par hai.
- Planner evaluation ek fitted expert pool aur ek PoE sampling seed use karta hai; repeated fits/seeds ki variability estimate nahi hui.
- Step 5 large-map results ek expert pool, ek PoE sampling seed aur ek planner-seed batch par based hain; repeated-seed aur repeated-fit variability abhi measure nahi hui.
- Figures aur yeh guide ready hain; slides, viewer agent aur final report/AI-use disclosure abhi baqi hain.
- Expert-generation model ka naam user-reported attribution hai, original chat metadata se independently verified nahi.
- Fresh-chat transcript/payload repo mein saved nahi. Full-data movement-phase report batch02 ki final revision se pehle bani thi, lekin chat ko woh rates bheje gaye thay ya nahi—yeh verify nahi ho saka; disclosure mein isay unresolved rakhein jab tak original chat check na ho.
