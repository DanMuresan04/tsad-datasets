# Seturi de date pentru detectorul HBOS+ pe FPGA

Depozitul conține cele trei seturi de date folosite în acest moment, fiecare cu:
- datele originale (`original/`);
- scriptul de preprocesare;
- fișierele rezultate, în formatul plăcii (`processed/`).

## Seturile de date folosite

- **Water** (calitatea apei potabile):
  - sursa: setul GECCO 2017 Industrial Challenge (`original/water_quality.csv`);
  - 122.334 de rânduri, eșantionare la 1 minut, 9 senzori și coloana `EVENT`.
- **Room** (ocuparea unei camere):
  - sursa: setul UCI Occupancy Detection (nr. 357, licență CC BY 4.0);
  - fișierele `datatraining.txt`, `datatest.txt` și `datatest2.txt`, eșantionare la 1 minut.
- **SynDrift-4** (set sintetic, generat cu instrumentul GutenTAG):
  - generat de scriptul `gen_drift4.py`, varianta `water2`, sămânța 20260925;
  - nu are o formă brută publicată: configurația GutenTAG și ieșirea ei brută sunt păstrate în `original/`.

Celelalte seturi de date pregătite (CWRU, Paderborn, IMS, GHL, ROAD, NASA, BATADAL, Hydraulic,
PRONTO, TEP, CAN-MIRGU) nu se folosesc deocamdată și nu sunt incluse în acest depozit.

## Formatul plăcii

- Fișiere CSV fără antet: `c0,c1,c2,c3,eticheta`, câte un eșantion pe linie.
- Valorile sunt numere întregi pe 32 de biți, nenegative.
- Eticheta este 0 (normal) sau 1 (anomalie).
- Pe placă, eticheta este memorată în bitul 127 al rândului DDR de 128 de biți. Din acest motiv,
  valorile senzorilor trebuie să rămână nenegative.
- Sfârșitul de linie este LF.
- `fpgacsv.py` scrie și verifică acest format.

## Preprocesarea

### Water (`water/prepare.py`)
1. Se citesc cele 122.334 de rânduri din `original/water_quality.csv`.
2. Se elimină rândurile cu valori lipsă în cele patru canale alese. Rămân 110.815 rânduri.
3. Se păstrează canalele pH, Redox, Leit și Cl_2 (primele patru după importanța caracteristicilor).
4. Fiecare valoare se transformă în întreg: `round(valoare × 65536)`.
5. Eticheta este 1 acolo unde `EVENT` este TRUE.
6. Se împarte în ordine temporală, la rândul 22.163:
   - `water_fullrate_prefix.csv`: antrenare, 22.163 de rânduri, 259 de anomalii;
   - `water_fullrate_detect.csv`: detecție, 88.652 de rânduri, 1.481 de anomalii.

### Room (`room/prepare.py`)
1. Se păstrează canalele Temperature, Humidity, Light și CO2. Coloana HumidityRatio se elimină.
2. Fiecare valoare se transformă în întreg: `round(valoare × 1000)`.
3. Eticheta este coloana `Occupancy` (1 = cameră ocupată, clasa tratată drept anomalie).
4. Fișierele rezultate:
   - `datatraining_stripped.csv`: antrenare, 8.143 de rânduri;
   - `datatest_stripped.csv`: 2.665 de rânduri;
   - `datatest2_stripped.csv`: 9.752 de rânduri;
   - `datatest_combined_stripped.csv`: datatest urmat de datatest2, 12.417 rânduri, folosit pentru evaluare.

### SynDrift-4 (`syndrift4/gen_drift4.py`)
1. GutenTAG generează, pentru fiecare dintre cele 4 canale:
   - o sinusoidă lentă, cu perioadă proprie (3.100, 4.700, 6.300 și 8.900 de rânduri);
   - o derivă polinomială (panta este un polinom Legendre de grad 2–5, diferit pe fiecare canal);
   - zgomot alb mic.
2. GutenTAG adaugă 65 de evenimente anormale, numai în zona de detecție:
   - fiecare eveniment durează 18–26 de rânduri și apare pe toate cele 4 canale;
   - pe fiecare canal, începutul este decalat cu 0–20 de rânduri;
   - fiecare eveniment are o deplasare a mediei și o creștere a zgomotului.
3. Scriptul adaugă, după GutenTAG:
   - câte un salt de nivel pe fiecare canal, neetichetat;
   - o derivă lentă de tip AR(1);
   - cuantizare pe o grilă de 0,02, ca rezoluția unui senzor.
4. Valorile se deplasează în domeniul pozitiv și se înmulțesc cu 65536 (`convert.py`).
5. Se împarte în:
   - `drift4w2_prefix.csv`: antrenare, 22.000 de rânduri, fără anomalii;
   - `drift4w2_detect.csv`: detecție, 88.000 de rânduri, 2.203 rânduri anormale (2,5 %).
6. Scriptul verifică, la final, că:
   - zona de antrenare nu conține anomalii;
   - există exact 65 de evenimente;
   - corelația dintre oricare două canale rămâne sub 0,5.

## Reproducerea fișierelor

- Water și Room:
  - `python3 prepare.py` regenerează `processed/` din `original/`;
  - `python3 prepare.py --verify DIR` compară rezultatul cu fișierele folosite de placă.
- SynDrift-4:
  - `python3 gen_drift4.py water2` regenerează totul;
  - scriptul are nevoie de mediul Python cu GutenTAG (`licenta/.venv-gutentag`).
- Verificare făcută la 3 decembrie 2026:
  - Water și SynDrift-4 sunt identice octet cu octet cu fișierele folosite de placă;
  - Room are aceleași valori, dar copiile vechi au sfârșit de linie CRLF.
