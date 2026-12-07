| Yöntem | Süre (ms) | Boyut | döndürme 90° | döndürme 30° (yansıtmalı kenar) | ölçek 0.5 (yeniden boyutlandırma) | kırpma (ortadaki %70) | parlaklık/kontrast (0.5·I + 20) | Gauss bulanıklık σ=2 | Gauss gürültü σ=15 | renk değişimi (R ve B takas) | **farklı görüntü (kedi)** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HOG | 7.9 | 8100 | 0.550 | 0.695 | 0.975 | 0.677 | 0.995 | 0.926 | 0.941 | 0.993 | **0.633** |
| LBP (uniform hist.) | 45.9 | 10 | 1.000 | 0.975 | 0.996 | 0.999 | 0.979 | 0.786 | 0.887 | 0.998 | **0.826** |
| Renk hist. (HSV H-S) | 0.7 | 960 | 1.000 | 0.985 | 0.991 | 0.920 | 0.347 | 0.973 | 0.642 | 0.000 | **0.334** |
| Renk hist. (BGR 8x8x8) | 0.5 | 512 | 1.000 | 0.985 | 0.999 | 0.902 | 0.233 | 0.988 | 0.931 | 0.064 | **0.123** |
