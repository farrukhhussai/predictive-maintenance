<div align="center">

# Motor Fault Detection for Predictive Maintenance

**Detects bearing wear, overload and cooling faults in induction motors from temperature, vibration, current and load readings**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)

by **[Farrukh Hussain](https://farrukhhussai.github.io/)** · Electrical Engineer (10+ years in plant electrical and instrumentation) · MEng ECE, University of Windsor

</div>

---

On a continuous production line, a motor that fails without warning stops the whole line. Most motor faults show up in the readings a plant already logs: winding temperature, vibration and current, read against load. This project trains a Random Forest to flag a faulty motor from those four signals. It is evaluated with metrics that stay honest when faults are rare.

![Results](figures/results.png)

## Results (1,000 held-out readings, 15.3 % faulty)

| Metric | Always predict "healthy" | Random Forest |
|---|---:|---:|
| Accuracy | 0.847 | **0.943** |
| Balanced accuracy | 0.500 | **0.921** |
| Fault recall (faults caught) | 0.000 | **0.889** |
| Fault precision | 0.000 | **0.773** |
| ROC-AUC | 0.500 | **0.983** |

| Fault type | Recall |
|---|---:|
| Bearing wear | 98.0 % |
| Overload | 88.5 % |
| Cooling fault | 80.8 % |

**Why the baseline column matters:** with 85 % healthy readings, a model that never raises an alarm already scores 84.7 % accuracy. Fault recall and balanced accuracy show whether a model really finds faults. Here it catches 136 of 153 faults (89 %) and raises 40 false alarms out of 847 healthy readings.

Cooling faults are the hardest to catch: they raise temperature at normal current, which overlaps with a healthy motor running at high load. That is why load is one of the inputs.

## The data

Real plant fault logs are rarely public, so `generate_data()` creates 4,000 labelled readings from engineering rules:

| Condition | Share | Signature |
|---|---:|---|
| Healthy | 85 % | Temperature and current rise with load; vibration 1 to 3 mm/s RMS (ISO 10816 good/satisfactory range) |
| Bearing wear | 5 % | Vibration rises by 1.2 to 4.5 mm/s, slight heating |
| Overload | 5 % | Current rises 2 to 6 A and temperature 5 to 15 °C together |
| Cooling fault (blocked fan, dirty fins) | 5 % | Temperature rises 8 to 20 °C at normal current |

Sensor noise makes the classes overlap, as on a real plant. The pipeline takes real readings with the same four columns.

## Method

- Stratified 75/25 train/test split, fixed random seed, so every run gives the same numbers
- Random Forest, 300 trees, `class_weight="balanced"` so rare faults are not ignored
- Reported against an "always healthy" baseline, with recall per fault type

## Run it

```bash
git clone https://github.com/farrukhhussai/predictive-maintenance.git
cd predictive-maintenance
pip install -r requirements.txt
python motor_fault.py
```

The script prints the tables above and saves `figures/results.png`.

## Related work

- [Electrical Engineering × AI projects](https://github.com/farrukhhussai/electrical-ai-projects): 10 projects, including motor fault classification from vibration spectra (FFT)
- [Safe RL for building HVAC](https://github.com/farrukhhussai/safe-rl-building-hvac): learning control that respects real equipment limits

[Portfolio](https://farrukhhussai.github.io/) · [LinkedIn](https://www.linkedin.com/in/farrukh-hussain-14415647/) · [Kaggle](https://www.kaggle.com/farrukhhussai)
