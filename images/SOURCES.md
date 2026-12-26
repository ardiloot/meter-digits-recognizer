# Where the pictures come from

Every picture is a single digit, cut out of a photo. Many were also turned and made smaller. A picture has the same license as its photo.

| Folder | Shows | License |
| --- | --- | --- |
| `water/wehrle-cold`, `water/wehrle-hot`, `water/lorenz`, `gas/elster` | Four meters of the author, 2021 to 2026 | [MIT](../LICENSE), like the code |
| `hard-cases` | The same four meters, only where version 0.3.0 was wrong or not sure | [MIT](../LICENSE), like the code |
| `water/badger` | A Badger Model 55, from [badger-55-watermeter](https://huggingface.co/datasets/S3CUR/badger-55-watermeter) by S3CUR | [CC BY 4.0] |
| `electricity/fae` | A FAE meter, from [ESP32_Analog_Meter_Reader_NN](https://github.com/HCastroApaza/ESP32_Analog_Meter_Reader_NN) by Harold Sebastian Michael Castro Apaza | [MIT] |
| `counters/odometers` | Cars. Names with `trodo` are from [TRODO](https://doi.org/10.17632/6y8m379mkt.2) by Kaouther Mouheb, Ali Yürekli, and Burcu Yılmazel, the others from the [photos](#photos) below | [CC BY 4.0], or as below |
| `*/others` | Many different meters and counters, from the [photos](#photos) below | As below |
| `no-digit` | Places without a digit on all of these photos | As above |
| [example_output.png](../example_output.png) | Pictures from `test`, with the answers of the network, for the README | As above |
| `glyphs.png` | The digits of 98 typefaces of [Google Fonts](https://github.com/google/fonts) (SIL Open Font License), for [wheels.py](../wheels.py) | [MIT](../LICENSE), like the code |

## Training and test

The network learns from `train`, and `test` is only for measuring. Compared with `train`, the pictures in `test` show

- the author's meters in other weeks
- the Badger meter on other days
- the FAE meter on other photos
- otherwise only other meters and other cars

Photos that may only be shared under the same license (CC BY-SA) are only in `test`. Pictures that look nearly the same as another one are left out, see [duplicates.py](../duplicates.py).

Also left out of `test` are turning wheels without one right answer: a wheel is between two digits if the gap between them is less than 5% from the middle, and a digit counts if it is more than 14%.

The digits of the author's meters are known from the photos before and after, because a meter only counts up. Those of the Badger meter and of TRODO come from their datasets, and all others were read by eye.

## Names

```text
train/<group>/<meter>/<digit>/<name>_<place>_<distance>.jpg
test/<group>/<meter>/<digit>/<name>.jpg
```

For example, `train/water/lorenz/9/water-lorenz-4-2_-16_107.jpg` is the second picture of a 9 on the fourth wheel. The 9 is 16% higher than the middle, and the next digit on the wheel is 107% away, both in % of 64 pixels.

- `<digit>`: `10` is a wheel that is turning, or no digit at all.
- `<name>`: the wheel or the photo, and a number. `247b` is the second row of digits on photo 247.
- `<place>` and `<distance>`: how much lower than the middle the digit is, and how far away the next one is. They are left out where nobody knows.

The digit is in the 40x64 pixels in the middle. Pictures in `train` have 64x128 pixels, because the network also learns from moved and turned ones.

## Photos

### Water meters

| Number | Photo | Author | License | Used in |
| --- | --- | --- | --- | --- |
| 5 | [0940jfBarangays West Kamias Road Creeks Bridges Landmarksfvf 04](https://commons.wikimedia.org/?curid=50921769) | Judgefloro | Public domain | `train` |
| 6 | [0940jfBarangays West Kamias Road Creeks Bridges Landmarksfvf 07](https://commons.wikimedia.org/?curid=50921772) | Judgefloro | Public domain | `train` |
| 13 | [09963jfRodriguez Street Bridge Estero de Vitas Balut Tondo Manilafvf 16](https://commons.wikimedia.org/?curid=56487328) | Judgefloro | [CC0] | `train` |
| 28 | [601ajfDaan Sarile Bitas Cabanatuan City Nueva Ecijafvf 26](https://commons.wikimedia.org/?curid=40502786) | Judgefloro | [CC BY-SA 4.0] | `test` |
| 29 | [601ajfDaan Sarile Bitas Cabanatuan City Nueva Ecijafvf 28](https://commons.wikimedia.org/?curid=40502789) | Judgefloro | [CC BY-SA 4.0] | `test` |
| 31 | [601ajfDaan Sarile Bitas Cabanatuan City Nueva Ecijafvf 30](https://commons.wikimedia.org/?curid=40502791) | Judgefloro | [CC BY-SA 4.0] | `test` |
| 32 | [A Water Meter Type LXSC-15E](https://commons.wikimedia.org/?curid=167896665) | JULIANISME | [CC BY-SA 4.0] | `test` |
| 38 | [Bonega water meter](https://commons.wikimedia.org/?curid=15177451) | Dmitry G | [CC BY-SA 3.0] | `test` |
| 41 | [Complete of water meters](https://commons.wikimedia.org/?curid=1855349) | Man | [CC BY-SA 3.0] | `test` |
| 44 | [Compteur Eau 01](https://commons.wikimedia.org/?curid=1467726) | patschw | Public domain | `train` |
| 48 | [Contador contador](https://commons.wikimedia.org/?curid=32325922) | Balaverde | [CC BY-SA 3.0] | `test` |
| 56 | [Haushaltswaserzähler warm und kalt PD 1](https://commons.wikimedia.org/?curid=20493731) | Bin im Garten | [CC BY-SA 3.0] | `test` |
| 57 | [Haushaltswaserzähler warm und kalt PD 3](https://commons.wikimedia.org/?curid=20493741) | Bin im Garten | [CC BY-SA 3.0] | `test` |
| 62 | [Hydrometer GmbH DE-07-MI004-PTB023 water meter-6095](https://commons.wikimedia.org/?curid=88598855) | © Raimond Spekking | [CC BY-SA 4.0] | `test` |
| 70 | [Itron Water Meter](https://commons.wikimedia.org/?curid=141372353) | Ganesh Dhamodkar | [CC BY 4.0] | `train` |
| 71 | [Izsu sayacı](https://commons.wikimedia.org/?curid=152211621) | Satirdan kahraman | [CC BY-SA 4.0] | `test` |
| 73 | [Kaltwasserzähler](https://commons.wikimedia.org/?curid=11075008) | Michelvoss | [CC BY-SA 3.0] | `test` |
| 105 | [Su sayacı-0101](https://commons.wikimedia.org/?curid=95235815) | M. Yalçın Yalhı | Public domain | `train` |
| 109 | [Thông số Qn thường hiển thị trên mặt đồng hồ đo nước](https://commons.wikimedia.org/?curid=109471483) | Ledangthp | [CC BY-SA 4.0] | `test` |
| 116 | [Vattenmätare skala](https://commons.wikimedia.org/?curid=11803901) | Holger.Ellgaard | [CC BY-SA 3.0] | `test` |
| 121 | [Vodoměry](https://commons.wikimedia.org/?curid=8627763) | ŠJů | [CC BY-SA 3.0] | `test` |
| 126 | [Wasseruhr-einstrahlig](https://commons.wikimedia.org/?curid=74021) | Clemens Pfeiffer | [CC BY 1.0] | `train` |
| 133 | [Water meter (aka) clip](https://commons.wikimedia.org/?curid=328839) | Georg Wiora (Dr. Schorsch), after a photo by André Karwath (Aka) | [CC BY-SA 2.5] | `test` |
| 134 | [Water meter (aka)](https://commons.wikimedia.org/?curid=217404) | André Karwath (Aka) | [CC BY-SA 2.5] | `test` |
| 135 | [Water meter - Andy Mabbett - 2015-04-14](https://commons.wikimedia.org/?curid=39667643) | Andy Mabbett | [CC BY-SA 4.0] | `test` |
| 141 | [Water meter register](https://commons.wikimedia.org/?curid=107725262) | Utilitysupplies | [CC BY-SA 3.0] | `test` |
| 142 | [Water Meter USA](https://commons.wikimedia.org/?curid=2826984) | Stilfehler | Public domain | `train` |
| 146 | [Water Pressure Gauge (2862206356)](https://commons.wikimedia.org/?curid=39341248) | Roger Braunstein | [CC BY 2.0] | `train` |
| 148 | [Water-Meter 43101-480x360 (4999891543)](https://commons.wikimedia.org/?curid=38382735) | Emilian Robert Vicol | [CC BY 2.0] | `train` |
| 150 | [Счётчик воды СГВ 15](https://commons.wikimedia.org/?curid=46602167) | Луносвет | [CC BY-SA 4.0] | `test` |
| 151 | [מד מים בשכונת נחלאות בירושלים](https://commons.wikimedia.org/?curid=156631367) | Orron100 | [CC BY-SA 4.0] | `test` |
| 333 | [Stichting Onze Woning watermeter, Hillegersberg, Rotterdam (2020) 03](https://commons.wikimedia.org/?curid=98728201) | Donald Trung Quoc Don (徵國單) | [CC BY-SA 4.0] | `test` |
| 376 | [Тахометрический счётчик воды](https://commons.wikimedia.org/?curid=127759759) | Rusosona | [CC BY-SA 4.0] | `test` |
| 386 | [Gas meter on lawn](https://commons.wikimedia.org/?curid=69293146), which is a water meter | Grendelkhan | [CC BY-SA 3.0] | `test` |
| 1283 | [Fossa nunca mais! Rede de esgoto chega para mais 18 mil moradores (51667210162)](https://commons.wikimedia.org/?curid=145145122) | Agência Brasília | [CC BY 2.0] | `train` |
| 1284 | [Hidrometro](https://commons.wikimedia.org/?curid=2126449) | eu | Public domain | `train` |
| 1285 | [Hidrômetro SAAE](https://commons.wikimedia.org/?curid=126536469) | Sintegrity | [CC BY-SA 4.0] | `test` |
| 1291 | [20260427 140935 April 2026 in Ramat Gan](https://commons.wikimedia.org/?curid=192994189) | Rakoon | [CC0] | `train` |
| 1303 | [0247jfSanta Maria Bulacan Roads Landmarksfvf 39](https://commons.wikimedia.org/?curid=59900255) | Judgefloro | [CC0] | `train` |
| 1305 | [0247jfSanta Maria Bulacan Roads Landmarksfvf 41](https://commons.wikimedia.org/?curid=59900260) | Judgefloro | [CC0] | `train` |
| 1307 | [0247jfSanta Maria Bulacan Roads Landmarksfvf 43](https://commons.wikimedia.org/?curid=59900261) | Judgefloro | [CC0] | `train` |
| 1311 | [0296jfSanta Maria Bulacan Roads Landmarksfvf 31](https://commons.wikimedia.org/?curid=59900727) | Judgefloro | [CC0] | `train` |
| 1312 | [09700jfSanta Cruz Tondo, Manila Tayuman Bridge Estero Drainagefvf 01](https://commons.wikimedia.org/?curid=57852918) | Judgefloro | [CC0] | `train` |
| 1364 | [20251021 092840 Water meter](https://commons.wikimedia.org/?curid=180375452) | Rakoon | [CC0] | `train` |
| 2000 | [yamaton/water-meter-reading: 2016-05-01_09_53.jpg](https://github.com/yamaton/water-meter-reading/blob/master/trainset_originals/2016-05-01_09_53.jpg) | © 2018 yamato matsuoka | [MIT] | `train` |
| 2003 | [yamaton/water-meter-reading: 2016-05-19_11_22.jpg](https://github.com/yamaton/water-meter-reading/blob/master/trainset_originals/2016-05-19_11_22.jpg) | © 2018 yamato matsuoka | [MIT] | `train` |
| 2005 | [yamaton/water-meter-reading: 2016-06-02_13_00.jpg](https://github.com/yamaton/water-meter-reading/blob/master/trainset_originals/2016-06-02_13_00.jpg) | © 2018 yamato matsuoka | [MIT] | `train` |
| 2007 | [yamaton/water-meter-reading: 2016-06-08_12_00.jpg](https://github.com/yamaton/water-meter-reading/blob/master/trainset_originals/2016-06-08_12_00.jpg) | © 2018 yamato matsuoka | [MIT] | `train` |
| 2009 | [yamaton/water-meter-reading: 2016-04-01_12_48.jpg](https://github.com/yamaton/water-meter-reading/blob/master/trainset_originals/old/2016-04-01_12_48.jpg) | © 2018 yamato matsuoka | [MIT] | `train` |
| 2012 | [yamaton/water-meter-reading: 2016-04-18_21_00.jpg](https://github.com/yamaton/water-meter-reading/blob/master/trainset_originals/old/2016-04-18_21_00.jpg) | © 2018 yamato matsuoka | [MIT] | `train` |
| 2014 | [yamaton/water-meter-reading: 2016-04-30_00_00.jpg](https://github.com/yamaton/water-meter-reading/blob/master/trainset_originals/old/2016-04-30_00_00.jpg) | © 2018 yamato matsuoka | [MIT] | `train` |
| 2016 | [suutari/meterelf: 20180814124604-00-e58.jpg](https://github.com/suutari/meterelf/blob/master/sample-images1/20180814124604-00-e58.jpg) | © 2018 Tuomas Suutari | [MIT] | `train` |
| 2026 | [suutari/meterelf: 20181001_113619-00-e15.jpg](https://github.com/suutari/meterelf/blob/master/sample-images2/20181001_113619-00-e15.jpg) | © 2018 Tuomas Suutari | [MIT] | `train` |
| 2137 | [matt-chv/AIWaterMeter: 2021-02-14-19_55_19.jpg](https://github.com/matt-chv/AIWaterMeter/blob/main/raw/2021-02-14-19_55_19.jpg) | © 2021 matthieu chevrier | [MIT] | `train` |
| 2141 | [mrwkhan/opencv-wasseruhr: example.jpg](https://github.com/mrwkhan/opencv-wasseruhr/blob/main/tests/example.jpg) | © 2026 mrwkhan | [MIT] | `train` |
| 2148 | [mrwkhan/opencv-wasseruhr: 20261109T192750076212Z_506.636.png](https://github.com/mrwkhan/opencv-wasseruhr/blob/main/wasseruhr_cv/model/images/20261109T192750076212Z_506.636.png) | © 2026 mrwkhan | [MIT] | `train` |
| 2155 | [mrwkhan/opencv-wasseruhr: 20261110T053747306553Z_506.657.png](https://github.com/mrwkhan/opencv-wasseruhr/blob/main/wasseruhr_cv/model/images/20261110T053747306553Z_506.657.png) | © 2026 mrwkhan | [MIT] | `train` |
| 2260 | [Drone-Spot/ha-meterparser: sample_water-1.jpg](https://github.com/Drone-Spot/ha-meterparser/blob/master/tests/custom_components/meterparser/sample_water-1.jpg) | Drone-Spot | [Apache 2.0] | `train` |
| 2261 | [Drone-Spot/ha-meterparser: sample_water-2.jpg](https://github.com/Drone-Spot/ha-meterparser/blob/master/tests/custom_components/meterparser/sample_water-2.jpg) | Drone-Spot | [Apache 2.0] | `train` |
| 2329 | [muhlba91/watermeter-image-processor: level-dark-q10.jpg](https://github.com/muhlba91/watermeter-image-processor/blob/main/testing/images/level-dark-q10.jpg) | muhlba91 | [Apache 2.0] | `train` |
| 2331 | [muhlba91/watermeter-image-processor: level-lit-q10.jpg](https://github.com/muhlba91/watermeter-image-processor/blob/main/testing/images/level-lit-q10.jpg) | muhlba91 | [Apache 2.0] | `train` |
| 2382 | [laurynas/utility-meter-digitizer: watermeter1.jpg](https://github.com/laurynas/utility-meter-digitizer/blob/main/samples/watermeter1.jpg) | © 2024 Laurynas Butkus | [MIT] | `train` |
| 2383 | [laurynas/utility-meter-digitizer: watermeter2.jpg](https://github.com/laurynas/utility-meter-digitizer/blob/main/samples/watermeter2.jpg) | © 2024 Laurynas Butkus | [MIT] | `train` |
| 2403 | [ueiya/watermeterreader: image_0.jpg](https://github.com/ueiya/watermeterreader/blob/master/resources/image_0.jpg) | © 2024 Ueiya | [MIT] | `train` |
| 2462 | [huizebruin/s0tool: watermeter.jpg](https://github.com/huizebruin/s0tool/blob/main/static/assets/watermeter.jpg) | © 2021 - 2026 Huizebruin.nl / S0tool.nl | [MIT] | `train` |

### Gas meters

| Number | Photo | Author | License | Used in |
| --- | --- | --- | --- | --- |
| 157 | [20190918 192129 Gas meter in Lodz, Poland 2019](https://commons.wikimedia.org/?curid=82888284) | Rakoon | [CC0] | `train` |
| 168 | [Creos, Elster BK-4G AT-102](https://commons.wikimedia.org/?curid=70083268) | Jwh at Wikipedia Luxembourg | [CC BY-SA 3.0 lu] | `test` |
| 182 | [Gas meter indicator](https://commons.wikimedia.org/?curid=169981) | RadRafe | Public domain | `train` |
| 184 | [Gasmeter van 2005 Vlaanderen](https://commons.wikimedia.org/?curid=59853403) | Ibu | [CC BY-SA 4.0] | `test` |
| 185 | [Gazomierz](https://commons.wikimedia.org/?curid=1954495) | Piotrm00 | Public domain | `train` |
| 192 | [Бытовой счетчик газа (газосчётчик, газовый счетчик).](https://commons.wikimedia.org/?curid=5917595) | Schekinov Alexey Victorovich | Public domain | `train` |
| 194 | [מונה גז מרכזי](https://commons.wikimedia.org/?curid=135183862) | Yoram Shoval | [CC BY-SA 4.0] | `test` |
| 302 | [Gaszähler 20201217 155347](https://commons.wikimedia.org/?curid=143319957) | Der Bauernseufzer | [CC BY-SA 4.0] | `test` |
| 398 | [GasMeter1212](https://commons.wikimedia.org/?curid=25488667) | Klaas "Z4us" V | [CC BY-SA 3.0] | `test` |
| 399 | [Gasmätare 1935](https://commons.wikimedia.org/?curid=12034247) | Holger.Ellgaard | [CC BY-SA 3.0] | `test` |
| 400 | [Gasmätare Göteborgs gasverk Nordgas 1959](https://commons.wikimedia.org/?curid=21860855) | Gegik | [CC BY-SA 3.0] | `test` |
| 402 | [GaszaehlerH2a](https://commons.wikimedia.org/?curid=141194340) | HelgeRieder | [CC0] | `train` |
| 403 | [Gaszähler mit Münzeinwurf J Braun Stuttgart](https://commons.wikimedia.org/?curid=22451504) | FA2010 | Public domain | `train` |
| 407 | [Gazomierz(1)](https://commons.wikimedia.org/?curid=60485805) | Aw58 | [CC BY-SA 4.0] | `test` |
| 421 | [Creos, Kromschröder BK6-101](https://commons.wikimedia.org/?curid=71407062) | Jwh at Wikipedia Luxembourg | [CC BY-SA 3.0 lu] | `test` |
| 423 | [Enbridge Gas meter](https://commons.wikimedia.org/?curid=82527811) | Sikander Iqbal | [CC BY-SA 4.0] | `test` |
| 429 | [Gas meters in Meng-Zhu Public House Community in Hsinchu](https://commons.wikimedia.org/?curid=89002409) | Tbatb | [CC BY-SA 4.0] | `test` |
| 431 | [Kromschröder BK6-2868](https://commons.wikimedia.org/?curid=95995225) | Heinz Reutersberg | [CC BY 4.0] | `train` |
| 1415 | [Compteur GAZPAR](https://commons.wikimedia.org/?curid=113047497) | Jolipixel | [CC BY-SA 4.0] | `test` |
| 1421 | [Paris, mairie du 10e arrdt, sous-sol, compteur à gaz 03](https://commons.wikimedia.org/?curid=49714105) | Coyau / Wikimedia Commons | [CC BY-SA 4.0] | `test` |
| 1429 | [Mycon gas mater](https://commons.wikimedia.org/?curid=2792613) | Shift at Japanese Wikipedia | [CC BY-SA 3.0] | `test` |
| 1438 | [Gasmeter voor gaspenningen-7806](https://commons.wikimedia.org/?curid=66532312) | Quistnix | [CC BY-SA 4.0] | `test` |
| 1446 | [Stichting Onze Woning meterkast, Hillegersberg, Rotterdam (2020) 10](https://commons.wikimedia.org/?curid=98728078) | Donald Trung Quoc Don (徵國單) | [CC BY-SA 4.0] | `test` |
| 1448 | [20251017 152509 Gas meter](https://commons.wikimedia.org/?curid=180375637) | Rakoon | [CC0] | `train` |
| 2274 | [suapapa/mqvision: ambiguous_digit_ng.jpg](https://github.com/suapapa/mqvision/blob/main/sample/ambiguous_digit_ng.jpg) | © 2025 Homin Lee | [MIT] | `train` |
| 2290 | [Badinbed/DMR: 15_1.jpg](https://github.com/Badinbed/DMR/blob/master/test/15_1.jpg) | Badinbed | [Apache 2.0] | `train` |
| 2317 | [hzeller/utility-reader: example-counter.png](https://github.com/hzeller/utility-reader/blob/main/img/example-counter.png) | © 2025 Henner Zeller | [MIT] | `train` |
| 2319 | [hzeller/utility-reader: example-initial.png](https://github.com/hzeller/utility-reader/blob/main/img/example-initial.png) | © 2025 Henner Zeller | [MIT] | `train` |
| 2401 | [bmxmale/ai-meter-reader: IMG_3290.jpg](https://github.com/bmxmale/ai-meter-reader/blob/main/example/IMG_3290.jpg) | © 2026 Mateusz Lerczak | [MIT] | `train` |

### Electricity meters

| Number | Photo | Author | License | Used in |
| --- | --- | --- | --- | --- |
| 308 | [Drehstromzähler Siemens](https://commons.wikimedia.org/?curid=89487910) | Bicycle Tourer | [CC BY-SA 4.0] | `test` |
| 310 | [Dresdner Energiemuseum 05](https://commons.wikimedia.org/?curid=72345238) | Derbrauni | [CC BY-SA 4.0] | `test` |
| 311 | [Dresdner Energiemuseum 06](https://commons.wikimedia.org/?curid=72345239) | Derbrauni | [CC BY-SA 4.0] | `test` |
| 317 | [Stromzähler DDR-Treptow 1966 Peenemünde-Museum 20230902](https://commons.wikimedia.org/?curid=137338990) | Zenwort | [CC BY-SA 4.0] | `test` |
| 341 | [Bad Gleichenberg-Waldsberg 69-electric meter-01ASD](https://commons.wikimedia.org/?curid=113793907) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 350 | [Electricity Meter Closeup](https://commons.wikimedia.org/?curid=48290858) | LordShadowWing | [CC BY-SA 4.0] | `test` |
| 351 | [Electricity meter](https://commons.wikimedia.org/?curid=40388945) | Editor abcdef | [CC0] | `train` |
| 354 | [Electricity meter type L7C2](https://commons.wikimedia.org/?curid=11930077) | Echtner | [CC BY-SA 3.0] | `test` |
| 363 | [Stromzaehler-01 hg](https://commons.wikimedia.org/?curid=159251038) | Hannes Grobe | [CC BY-SA 4.0] | `test` |
| 369 | [Strujomer Iskra T3CDV](https://commons.wikimedia.org/?curid=138471744) | Milicevic01 | [CC BY-SA 4.0] | `test` |
| 372 | [ThreePhaseElectricityMeter](https://commons.wikimedia.org/?curid=17854608) | Ali@gwc.org.uk at en.wikipedia | [CC BY-SA 2.5] | `test` |
| 373 | [Transparent Electricity Meter found in Israel](https://commons.wikimedia.org/?curid=27772048) | Kay010203 | [CC BY-SA 3.0] | `test` |
| 374 | [Vorarlberger Kraftwerke-Energy meter (electro)-09ASD crop-10kWh](https://commons.wikimedia.org/?curid=137319071) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 375 | [Vorarlberger Kraftwerke-Energy meter (electro)-09ASD crop](https://commons.wikimedia.org/?curid=137317058) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 1022 | [20150305 Contatore Mano soldo Moneta](https://commons.wikimedia.org/?curid=45290164) | Federico Candoni | [CC BY-SA 4.0] | `test` |
| 1040 | [Czech-electric-meter](https://commons.wikimedia.org/?curid=322652) | Petr.adamek | Public domain | `train` |
| 1041 | [DMM Ziffernrollen](https://commons.wikimedia.org/?curid=12631312) | Saure | [CC BY-SA 3.0 de] | `test` |
| 1042 | [Drehstromzaehler-Obernjesa](https://commons.wikimedia.org/?curid=31937475) | Werner Harbig | [CC0] | `train` |
| 1046 | [Electricity Counter](https://commons.wikimedia.org/?curid=334307) | Georg Wiora (Dr. Schorsch) | [CC BY-SA 3.0] | `test` |
| 1055 | [Exkurze vozovna Pisárky (18)](https://commons.wikimedia.org/?curid=48708363) | MIGORMCZ | [CC BY-SA 4.0] | `test` |
| 1065 | [Hafslund metre norway IMG 8762](https://commons.wikimedia.org/?curid=46583407) | Bjoertvedt | [CC BY-SA 4.0] | `test` |
| 1075 | [Kassierdrehstromzaehler](https://commons.wikimedia.org/?curid=124215) | Stahlkocher | [CC BY-SA 3.0] | `test` |
| 1082 | [Medidor monofásico](https://commons.wikimedia.org/?curid=27570141) | Rjcastillo | [CC BY-SA 3.0] | `test` |
| 1089 | [Mono classique](https://commons.wikimedia.org/?curid=11080095) | pierre | [CC BY-SA 3.0] | `test` |
| 1111 | [StromzaehlerH2a](https://commons.wikimedia.org/?curid=141192845) | HelgeRieder | [CC0] | `train` |
| 1121 | [Tierpark Stralsund (2012-06-25), by Klugschnacker in Wikipedia (20)](https://commons.wikimedia.org/?curid=20051801) | Klugschnacker | [CC BY-SA 3.0] | `test` |
| 1127 | [Wechselstromzaehler](https://commons.wikimedia.org/?curid=276580) | SSt | [CC BY-SA 3.0] | `test` |
| 1128 | [Wechselstromzähler Keiser & Schmidt](https://commons.wikimedia.org/?curid=57511356) | Johannes Maximilian | [CC BY-SA 4.0] | `test` |
| 1138 | [StromzählerRundsteuer](https://commons.wikimedia.org/?curid=162910191) | Electronicfox | [CC BY-SA 4.0] | `test` |
| 1139 | [Vorarlberger Kraftwerke-Energy meter (electro)-03ASD](https://commons.wikimedia.org/?curid=107428924) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 1141 | [Vorarlberger Kraftwerke-Energy meter (electro)-05ASD](https://commons.wikimedia.org/?curid=107428934) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 1142 | [Vorarlberger Kraftwerke-Energy meter (electro)-06ASD](https://commons.wikimedia.org/?curid=107428935) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 1143 | [Vorarlberger Kraftwerke-Energy meter (electro)-07ASD](https://commons.wikimedia.org/?curid=107428938) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 1144 | [Vorarlberger Kraftwerke-Energy meter (electro)-08ASD](https://commons.wikimedia.org/?curid=107428941) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 1145 | [Vorarlberger Kraftwerke-Energy meter (electro)-09ASD crop-3kWh](https://commons.wikimedia.org/?curid=137321028) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 1146 | [Vorarlberger Kraftwerke-Energy meter (electro)-09ASD](https://commons.wikimedia.org/?curid=107428942) | Asurnipal | [CC BY-SA 4.0] | `test` |
| 1167 | [KWH Meter Listrik PLN Di Kebumen Jateng Indonesia](https://commons.wikimedia.org/?curid=127243176) | DARMAS BS | [CC BY-SA 4.0] | `test` |
| 1196 | [20200221 095553 Licznik energii elektrycznej w Łodzi Poland2020](https://commons.wikimedia.org/?curid=87352531) | Rakoon | [CC0] | `train` |
| 1216 | [3-фазный счетчик](https://commons.wikimedia.org/?curid=35289316) | Липунов Г. А. | [CC0] | `train` |
| 1223 | [Электросчётчик, пакетник и сгоревший автомат](https://commons.wikimedia.org/?curid=89835489) | Monoklon | [CC BY 4.0] | `train` |
| 1228 | [SA4U-I672M](https://commons.wikimedia.org/?curid=31912128) | Dmitry G | [CC BY-SA 3.0] | `test` |
| 1237 | [1993 Tatung TT-9 D-68T watthour meter](https://commons.wikimedia.org/?curid=12690160) | Solomon203 | [CC BY-SA 3.0] | `test` |
| 1257 | [Tatung M-21T 20190216](https://commons.wikimedia.org/?curid=76880678) | Solomon203 | [CC BY-SA 4.0] | `test` |
| 1518 | [The South Eastern Electricity Board electricity meter](https://commons.wikimedia.org/?curid=126600839) | Andy Li | [CC0] | `train` |
| 2161 | [cdeck3r/SmartMeter: metercam_numbers.png](https://github.com/cdeck3r/SmartMeter/blob/master/docs/img/metercam_numbers.png) | © 2020 Christian Decker | [MIT] | `train` |
| 2202 | [nvoehsen/pi-smart-meter: dumbmeter.jpg](https://github.com/nvoehsen/pi-smart-meter/blob/master/doc/dumbmeter.jpg) | © 2015 nvoehsen | [MIT] | `train` |
| 2204 | [nvoehsen/pi-smart-meter: dumbmeter_large.jpg](https://github.com/nvoehsen/pi-smart-meter/blob/master/doc/dumbmeter_large.jpg) | © 2015 nvoehsen | [MIT] | `train` |
| 2291 | [Badinbed/DMR: timg.jpg](https://github.com/Badinbed/DMR/blob/master/test/timg.jpg) | Badinbed | [Apache 2.0] | `train` |
| 2308 | [jonasmock/Tensorflow_Energy_Monitoring: 29-09-2019-15-40-03.png](https://github.com/jonasmock/Tensorflow_Energy_Monitoring/blob/master/readme_images/29-09-2019-15-40-03.png) | © 2019 Jonas Mock | [MIT] | `train` |

### Odometers of cars

| Number | Photo | Author | License | Used in |
| --- | --- | --- | --- | --- |
| 199 | [21680OnehundredThousand (8150276962)](https://commons.wikimedia.org/?curid=163726902) | penske666 | [CC BY-SA 2.0] | `test` |
| 200 | [78 Chrysler New Yorker Brougham (8133727507)](https://commons.wikimedia.org/?curid=40117494) | Greg Gjerdingen | [CC BY 2.0] | `train` |
| 221 | [Kilometerteller](https://commons.wikimedia.org/?curid=28005) | M.Minderhoud | [CC BY-SA 3.0] | `test` |
| 222 | [Kilometerzähler](https://commons.wikimedia.org/?curid=1726798) | S. Terfloth (Sese_Ingolstadt) | [CC BY-SA 2.5] | `test` |
| 227 | [Odometer as of 5 5 2011 (5691051287)](https://commons.wikimedia.org/?curid=142193826) | William J Sisti | [CC BY-SA 2.0] | `test` |
| 229 | [Odometer in a 1998 Ford F-150 at 99,173 mi (5917625346)](https://commons.wikimedia.org/?curid=56956091) | cogdogblog | [CC BY 2.0] | `train` |
| 230 | [Odometer rollover](https://commons.wikimedia.org/?curid=3089111) | Hellbus | Public domain | `train` |
| 231 | [Odometer](https://commons.wikimedia.org/?curid=345229) | Georg Wiora (Dr. Schorsch) | [CC BY-SA 3.0] | `test` |
| 240 | [Red Dog at 150k (15485740028)](https://commons.wikimedia.org/?curid=56971273) | cogdogblog | [CC BY 2.0] | `train` |
| 242 | [Time to Turn the Dials (5933905854)](https://commons.wikimedia.org/?curid=56957002) | cogdogblog | [CC BY 2.0] | `train` |

### Other counters

| Number | Photo | Author | License | Used in |
| --- | --- | --- | --- | --- |
| 209 | [Decadic wheels](https://commons.wikimedia.org/?curid=12236381) | Sgridò | [CC BY-SA 3.0] | `test` |
| 246 | [2015-03-07 - Thinktank - Sasha Taylor - 165](https://commons.wikimedia.org/?curid=39269705) | Sasha Taylor | [CC BY-SA 4.0] | `test` |
| 247 | [Bantam answering machine 4 digit counter (9625022879)](https://commons.wikimedia.org/?curid=82440977) | tony_duell | [CC BY 2.0] | `train` |
| 248 | [Bantam answering machine But only 3 shown (9625018639)](https://commons.wikimedia.org/?curid=82440976) | tony_duell | [CC BY 2.0] | `train` |
| 254 | [Bruns Monocord-6020 - cassette drive unit - mechanical counter-0130](https://commons.wikimedia.org/?curid=79272374) | © Raimond Spekking | [CC BY-SA 4.0] | `test` |
| 257 | [CountersMechanical.agr](https://commons.wikimedia.org/?curid=6605346) | ArnoldReinhold | [CC BY-SA 3.0] | `test` |
| 258 | [Engine hour meter ~26w18weh](https://commons.wikimedia.org/?curid=200298088) | Grzegorz W. Tężycki | [CC BY-SA 4.0] | `test` |
| 259 | [Grundig TK121 - tape counter-2680](https://commons.wikimedia.org/?curid=107805227) | © Raimond Spekking | [CC BY-SA 4.0] | `test` |
| 261 | [Harding's Improved Counter - 53622690029](https://commons.wikimedia.org/?curid=146951473) | Tim Sheerman-Chase | [CC BY 2.0] | `train` |
| 262 | [Hardings Improved Counter (geograph 5908761)](https://commons.wikimedia.org/?curid=105683851) | Ian S | [CC BY-SA 2.0] | `test` |
| 267 | [Lightning strike counter](https://commons.wikimedia.org/?curid=53603985) | Nikola Smolenski | [CC BY-SA 4.0] | `test` |
| 272 | [Revox A77 tape recorder (3502657800)](https://commons.wikimedia.org/?curid=81671466) | s_p_a_c_e_m_a_n | [CC BY 2.0] | `train` |
| 274 | [Tape recorder IMG 20150201 175520 (16885978731)](https://commons.wikimedia.org/?curid=83533784) | Sameer Verma | [CC BY-SA 2.0] | `test` |
| 276 | [Technics RS-M270x mechanical counter](https://commons.wikimedia.org/?curid=113425445) | Retired electrician | [CC0] | `train` |
| 283 | [Teller (6)](https://commons.wikimedia.org/?curid=4655443) | Biol | Public domain | `train` |
| 285 | [Unleaded gasoline pump](https://commons.wikimedia.org/?curid=194863025) | UnifiedFunctionality | [CC BY-SA 3.0] | `test` |
| 293 | [Счётчик мех](https://commons.wikimedia.org/?curid=11754602) | Сергин В. А. | Public domain | `train` |
| 1542 | [Textile counter](https://commons.wikimedia.org/?curid=74733736) | Gvidelock | [CC BY-SA 4.0] | `test` |

## MIT license

This is the license of the pictures in `electricity/fae`. The photos marked MIT have the same one, with the year and the name in the table.

```text
MIT License

Copyright (c) 2025 HAROLD SEBASTIAN MICHAEL CASTRO APAZA

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

[CC0]: https://creativecommons.org/publicdomain/zero/1.0/
[MIT]: #mit-license
[Apache 2.0]: https://www.apache.org/licenses/LICENSE-2.0
[CC BY 1.0]: https://creativecommons.org/licenses/by/1.0/
[CC BY 2.0]: https://creativecommons.org/licenses/by/2.0/
[CC BY 4.0]: https://creativecommons.org/licenses/by/4.0/
[CC BY-SA 2.0]: https://creativecommons.org/licenses/by-sa/2.0/
[CC BY-SA 2.5]: https://creativecommons.org/licenses/by-sa/2.5/
[CC BY-SA 3.0]: https://creativecommons.org/licenses/by-sa/3.0/
[CC BY-SA 3.0 de]: https://creativecommons.org/licenses/by-sa/3.0/de/
[CC BY-SA 3.0 lu]: https://creativecommons.org/licenses/by-sa/3.0/lu/
[CC BY-SA 4.0]: https://creativecommons.org/licenses/by-sa/4.0/
