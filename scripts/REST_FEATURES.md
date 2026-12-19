# Feature REST

Il notebook `20261209_REST_v1.ipynb` usa il profilo predefinito [report61](REST61.md). Le 61 misure del report, i salvataggi e i controlli di riproducibilità sono descritti in quella guida.

## Modalità personalizzata per analisi separate

Gli esempi seguenti descrivono l’API selettiva precedente. Le liste esplicite attivano questa modalità. Salvare i risultati esplorativi in una cartella diversa da quella del report.

```python
temporal = ["hjorth"]
connectivity = []
spectral = []

rest_results, json_data = tmsr.extractRestFeatures(
    postICA_rest=rest_final,
    json_data=json_data,
    experiment_dir=experiment_dir,
    sub=sub,
    temporal=temporal,
    connectivity=connectivity,
    spectral=spectral,
    save=True,
)
```

Questo esempio estrae solo mobilità e complessità di Hjorth. I nomi delle liste
identificano gruppi di misure: un selettore può quindi produrre più feature.

## Selettori disponibili

| Famiglia | Selettore | Risultati con bande e riferimenti predefiniti |
|---|---|---|
| `spectral` | `fooof_aperiodic` (alias `aperiodic`) | Esponente e offset FOOOF: 2 |
| | `relative_power` | Potenza relativa nelle cinque bande: 5 |
| | `corrected_power` | Potenza corretta per la componente aperiodica: 5 |
| | `fooof_periodic` (alias `peaks`) | Frequenza, altezza e larghezza del picco nelle cinque bande: 15 |
| | `fooof` | Include `fooof_aperiodic` e `fooof_periodic`: 17, senza duplicare i risultati |
| | `absolute_power` | Potenza assoluta nelle cinque bande: 5, opzionali |
| `connectivity` | `wpli2_debiased` | wPLI² debiased, cinque bande × due riferimenti: 10 |
| | `imcoh` (alias `imcoh_abs`) | Coerenza immaginaria assoluta, cinque bande × due riferimenti: 10 |
| | `psi` | Phase Slope Index, cinque bande × due riferimenti: 10, opzionali |
| | `gc` | GC sinistra→destra, destra→sinistra e netta, sei bande × due riferimenti: 36, opzionali |
| | `trgc` | GC netta corretta per inversione temporale, sei bande × due riferimenti: 12, opzionali |
| `temporal` | `lz` | Lempel–Ziv normalizzata: 1 |
| | `hjorth` | Mobilità e complessità: 2 |
| | `permutation_entropy` | Entropia di permutazione: 1 |
| | `sample_entropy` | Sample entropy: 1 |
| | `acf_decay` | Primo attraversamento di 1/e dell'autocorrelazione: 1 |
| | `rms_variability` | Variabilità robusta dell'RMS: 1 |
| | `rest_pcist` | Media aritmetica e deviazione standard campionaria dei PCIst primari di 100 medie, ciascuna di 100 trial REST: 2; sweep separato nelle diagnostiche |

Le cinque bande predefinite sono delta 1–4, theta 4–8, alfa 8–13, beta 13–30
e gamma 30–40 Hz. GC/TRGC comprendono anche il totale 1–40 Hz. I due riferimenti
di connettività sono riferimento medio e CSD; le ROI sono gruppi di sensori.

La selezione iniziale nel notebook produce **56 feature**: 27 spettrali,
20 di connettività e 9 temporali/complessità. Aggiungendo `gc` e `trgc`
si ottiene il pannello ampliato da **104**.

Per combinare le misure richieste per nome:

```python
temporal = ["hjorth"]
connectivity = ["psi"]
spectral = ["fooof"]
```

La feature globale PSI è la media del valore assoluto sulle 15 coppie delle
sei ROI. Riassume l'intensità della PSI, senza conservare una direzione netta
del collegamento nel singolo valore aggregato.

## Liste, opzioni e compatibilità

- Se almeno una delle tre liste viene passata, la selezione è esplicita.
  Una famiglia con `[]` o `None` è disabilitata. Per esempio,
  `temporal=["hjorth"]` da sola abilita solo Hjorth.
- I nomi non riconosciuti generano un errore: non vengono ignorati.
- I nomi sono insensibili alle maiuscole; spazi e trattini sono normalizzati
  a underscore, per esempio `FOOOF Aperiodic` e `fooof_aperiodic` sono equivalenti.
  Gli alias vengono ricondotti ai nomi canonici nei metadati della selezione;
  ripetere una misura o indicarla sia direttamente sia tramite `fooof` non
  duplica il calcolo o le colonne.
- Se tutte e tre le liste sono omesse o `None`, resta il comportamento
  precedente della funzione. I flag `rest_compute_*`, il confronto pre/post ICA
  e il PCIst allineato ai trigger TEP appartengono a questa modalità precedente.
- Nella modalità selettiva le tre liste controllano il calcolo. Passare
  `preICA_rest` o `pcist_module_name` non abilita automaticamente confronti
  pre/post ICA o analisi sui trigger TEP.
- Se `rest_pcist` è selezionato, i parametri `pcist_*` di `json_data` definiscono
  il calcolo primario e lo sweep delle baseline, come nel TEP. Il flag
  `do_pcist` non sostituisce la selezione `temporal=["rest_pcist"]`.

Le opzioni di calcolo sono raggruppate per famiglia:

```python
feature_options = {
    "spectral": {"fooof_window_seconds": 4.0, "fit_range": [4.0, 40.0]},
    "connectivity": {"n_epochs": 10},
    "temporal": {"pcist_windows": 100, "pcist_replicates": 100, "pcist_seed": 42},
}
# Passare feature_options=feature_options alla stessa chiamata.
```

Le opzioni vanno cambiate mantenendo una configurazione coerente tra soggetti;
valori e nomi non validi generano un errore. Omettere `feature_options` utilizza
i valori predefiniti.

## Metodi e interpretazione

FOOOF REST usa finestre native da 4 s e fit 4–40 Hz, come descritto sotto.
Questo default è distinto dalla ricetta TEP.
`relative_power` e `absolute_power` mantengono il percorso precedente:
SciPy, finestre Hamming da 4 s a 128 Hz, overlap 50%, FFT 1024 e PSD in µV²/Hz.
La connettività usa MNE/MNE-Connectivity su 10 finestre disgiunte da 8 s,
con riferimento medio e CSD. Lempel–Ziv usa AntroPy su finestre da 8 s.
Hjorth, entropie, ACF e RMS usano finestre da 5 s a 256 Hz, AntroPy per le
entropie e formule esplicite NumPy/SciPy per Hjorth, ACF e RMS.
Il REST-PCIst mantiene la frequenza del segnale finale.
Finestre e aggregazioni sono riportate nelle diagnostiche.

Il segnale storico del progetto ha una banda disponibile circa 1,59–45 Hz:
il tratto inferiore della delta e le zone attenuate dai filtri risentono del
filtraggio. Limitare il fit FOOOF a 4–40 Hz non applica un altro filtro
e non recupera le frequenze attenuate nel segnale già preprocessato.
La disponibilità di un numero non prova da sola la qualità del fit o la
validità biologica della misura.

`rest_pcist` costruisce 100 repliche, ciascuna media di 100 trial di EEG
spontaneo, calcola il PCIst su ogni media e ne riassume la distribuzione.
È un descrittore **esplorativo**, senza stimolo;
è distinto dal PCIst null/control allineato ai trigger TEP e non equivale
a una misura perturbazionale validata.

Un picco non rilevato produce `None`, non zero. GC/TRGC non stimabili per rango
o condizionamento insufficienti restano mancanti, con il motivo nelle
diagnostiche. Le 56/104 colonne attese possono quindi contenere valori mancanti.

## FOOOF REST: finestre 4 s e fit 4–40 Hz

La versione `rest-selected-1.6` usa per default il metodo `fooof-rest-2.0`
per `fooof_aperiodic`, `fooof_periodic` e il fit di `corrected_power`.
La PSD e il fit lavorano alla frequenza di campionamento del `Raw` finale,
in **V²/Hz**, senza ricampionamento, nuovo riferimento o filtro aggiuntivo.
Il range **4–40 Hz** limita soltanto i punti usati dal modello FOOOF:
non è una nuova banda di filtraggio e non modifica il segnale di ingresso.

Sono mantenuti i canali EEG finali già interpolati ed esclusi solo quelli
ancora in `raw.info["bads"]`. Ogni tratto finito e privo di annotazioni
BAD/EDGE viene elaborato separatamente. Le finestre Welch non attraversano
giunte, intervalli esclusi o campioni non finiti. I tratti più corti della
finestra richiesta sono esclusi: non vengono concatenati né accorciati
per ottenere comunque una stima.

SciPy Welch usa finestre **Hann da 4 s**, overlap 50%, media aritmetica,
`nperseg=round(4 * Fs)` e `nfft=nperseg`, senza zero padding.
La PSD globale è la media delle PSD dei tratti, pesata per il numero di
finestre complete di ciascun tratto: equivale a dare lo stesso peso a
ogni finestra. Per Fs 128, 512 e 4096 Hz la griglia è **0,25 Hz**.
I conteggi effettivi dei campioni, overlap e durata sono registrati anche
quando una Fs frazionaria richiede arrotondamento ai campioni.
È necessaria almeno una finestra completa e una griglia con almeno tre
bin nel range di fit; un range oltre il Nyquist nativo non è ammesso.

FOOOF conserva `aperiodic_mode="fixed"` e gli altri default della libreria,
compresi i criteri e il numero massimo dei picchi. Non vengono aggiunte
soglie o limiti ai picchi per velocizzare il calcolo.

```python
feature_options = {
    "spectral": {
        "fooof_window_seconds": 4.0,
        "fit_range": [4.0, 40.0],
    },
    "temporal": {"pcist_windows": 100, "pcist_replicates": 100, "pcist_seed": 42},
}
```

`fooof_window_seconds` accetta una durata positiva finita oppure `None`.
Le opzioni `sfreq`, `window_seconds`, `overlap` e `nfft` riguardano invece
solo `relative_power` e `absolute_power`, che conservano la ricetta Hamming
precedente. I campi legacy `rest_features_aperiodic_fmin/fmax` non delimitano
il fit della modalità selettiva.

`fooof|offset` e `fooof|exponent` conservano chiavi e aggregazione: media
aritmetica dei parametri dei canali con fit valido. L'offset è in
**log10(V²/Hz)**. I singoli fit sono in
`rest_results["diagnostics"]["spectral"]["channels"]`, con alias
`intercept=offset`, `slope=exponent`, `fiterror=error`, `r2=r_squared` e
`n_resonances=n_peaks`. `slope` indica il parametro `exponent` del modello,
non il coefficiente negativo della retta in log-log.
I picchi periodici derivano dallo stesso fit; per ogni banda si riassume
il picco dominante dei canali che ne hanno uno. Un picco assente rimane `None`.

`corrected_power` sottrae il modello aperiodico dalla medesima PSD nativa,
quindi converte in µV²/Hz per l'integrazione nelle bande. Il risultato è
in **µV²** e può essere negativo, senza clipping a zero.
La delta 1–4 Hz non è interamente coperta dal fit 4–40 Hz: le sue quattro
feature FOOOF (`corrected_power`, `peak_cf`, `peak_pw`, `peak_bw`) restano
**`None` con il motivo nelle diagnostiche**, senza estrapolazione.
Potenza relativa e assoluta delta mantengono il proprio calcolo separato.
Il pannello conserva le **56** chiavi iniziali, ma non garantisce 56 valori
non mancanti. Anche picchi assenti e fit falliti possono produrre mancanti.
Errori di fit, R² e numero di canali sono registrati, senza soglia automatica su R².

Con `save=True`, un calcolo FOOOF produce anche
`5.Extra/FE/<sub>_REST_fooof_channels.csv`, con colonne `channel`,
`channel_index`, `intercept`, `slope`, `fiterror`, `r2`, `n_resonances`,
`status` e `reason`. Il percorso è in `rest_results["files"]["fooof_channels_csv"]`
e nel campo `REST_fooof_channels_csv` del JSON dei parametri.
Questi dettagli non aggiungono feature scalari. I metadati in
`rest_results["diagnostics"]["spectral"]["fooof"]` includono range effettivo,
unità, `welch.nperseg`, `nfft`, numero di finestre, griglia e tratti usati/esclusi.

Il default REST **non è equivalente al TEP**. Il TEP post hoc con fit 4–40 Hz
usa una finestra lunga quanto la singola epoca (circa 0,8 s), non 4 s:
lo stesso intervallo del fit non rende uguali risoluzione e segnale di ingresso.
La procedura TEP del notebook, con Welch 1024 campioni e fit completo,
resta a sua volta distinta e non viene modificata.

Per riprodurre esplicitamente quest'ultima ricetta storica:

```python
feature_options = {
    "spectral": {"fooof_window_seconds": None, "fit_range": None},
}
```

Solo con **entrambi** i valori `None`, il metodo è `fooof-tep-1.0` e
`equivalent_to_tep=True`: Welch 1024 campioni sui tratti puliti concatenati,
con il fallback corto di SciPy, e fit completo delle frequenze positive.
La dichiarazione di equivalenza riguarda algoritmo e configurazione sullo
stesso identico input; REST spontaneo, epoche TEP e aggregazioni per canale
restano differenti. Un solo `None` non attiva questa equivalenza.

La versione 1.5 usava per default questa ricetta completa; il precedente
FOOOF REST a 128 Hz, fit 1–40 Hz e PSD in µV²/Hz era un ulteriore metodo storico.
Il cambio di unità da µV²/Hz a V²/Hz riduce l'offset di 12 a parità di spettro
e fit, ma non ricostruisce i cambi di PSD, finestre e range. Per confronti
omogenei occorre riestrarre i soggetti con la stessa versione/configurazione.
PCIst resta `rest-pcist-3.2`; liste e flag del notebook sono invariati.

## REST-PCIst: medie di trial, baseline primaria e sweep

L'aggiornamento del **09/12/2026** usa `common/tmspath_pcist.py` per condividere tra
REST e TEP la griglia delle baseline entro i limiti richiesti. Le due pipeline
leggono le stesse chiavi `pcist_*` e chiamano separatamente lo stesso core
originale `calc_PCIst`. Il notebook corrente fissa **100 trial per media e
100 repliche**; questo numero di trial resta indipendente dal numero di
trial TEP. Il core riceve la matrice canali × tempo della media di ciascuna
replica, sulla quale vengono eseguiti due calcoli distinti:

1. **Primario:** un PCIst con baseline fissa. `rest_pcist|mean` e
   `rest_pcist|std` sono rispettivamente **media aritmetica e deviazione standard
   campionaria (SD)** dei risultati primari validi delle 100 medie. La SD usa
   `ddof=1`, cioè il divisore `n_validi - 1`, e richiede almeno due repliche
   valide. Con una sola replica, la media resta disponibile, la SD è `None`
   e il gruppo ha stato `partial`. Ogni PCIst è calcolato sulla media di 100 trial.
2. **Sweep:** un PCIst per ciascuna baseline della griglia. Per ogni replica si
   conservano le righe dello sweep, la mediana e l'IQR dei valori validi.
   Il riepilogo tra repliche calcola **media aritmetica e SD campionaria della distribuzione delle
   mediane dello sweep delle singole medie**. Gli IQR delle singole repliche restano
   nei rispettivi dettagli. La mediana delle sei baseline dentro ogni replica
   è mantenuta. Anche questa SD usa `ddof=1` e resta non disponibile con meno
   di due mediane valide. Queste statistiche sono separate dalla media e dalla SD primarie e non
   aggiungono colonne alle **56 feature**.

I parametri condivisi in `json_data` sono:

```python
json_data.update({
    "pcist_baseline_window_ms": (-150.0, -10.0),
    "pcist_response_window_ms": (10.0, 300.0),
    "pcist_k": 1.2,
    "pcist_min_snr": 1.1,
    "pcist_max_var": 99.0,
    "pcist_n_steps": 100,
    "pcist_embed": False,
    "pcist_baseline_corr": False,
    "pcist_baseline_sweep": True,
    "pcist_baseline_sweep_start_ms": -300.0,
    "pcist_baseline_sweep_end_ms": -10.0,
    "pcist_baseline_sweep_step_ms": 50.0,
    "pcist_baseline_sweep_min_duration_ms": 50.0,
})
feature_options = {
    "temporal": {"pcist_windows": 100, "pcist_replicates": 100, "pcist_seed": 42},
}
```

Con questi valori, lo sweep termina sempre a −10 ms e usa inizi a −60,
−110, −160, −210, −260 e −300 ms. La griglia include il limite −300 ms
senza oltrepassarlo a −310 ms. `pcist_baseline_sweep=False` disabilita
soltanto lo sweep; il calcolo primario resta attivo se `rest_pcist` è nella lista.

Il PCIst usa la frequenza di campionamento del `Raw` REST finale, senza
ricampionamento a 256 Hz. I limiti dei trial vengono da
`epochs_timewindow_min/max` in `json_data`, in secondi. Nel notebook corrente
sono −0,4 e +0,4 s: i campioni vanno da `round(-0.4 * Fs)` a
`round(0.4 * Fs)`, estremi inclusi, con zero sulla griglia. I canali già
interpolati nel segnale finale sono mantenuti. I canali ancora marcati in
`raw.info["bads"]` sono esclusi e, se presenti, il riferimento medio viene
ricalcolato sui rimanenti; altrimenti si conserva il riferimento finale.
Gli elenchi storici di canali bad nel JSON non rimuovono quelli già interpolati.
Il segnale mantiene le unità in volt.
Il core alla frequenza finale può richiedere più tempo e RAM, soprattutto
a frequenze elevate e con lo sweep attivo.

La media viene centrata sull'intervallo definito da `baseline_cor_tmin/max`
in `json_data`, in secondi: nel notebook corrente [−150, 0] ms, inclusivo
secondo la convenzione MNE. Questa preparazione è distinta da `pcist_baseline_corr`,
che controlla la correzione aggiuntiva nel core; le maschere del core PCIst
mantengono la loro convenzione con estremo destro escluso.

`feature_options["temporal"]` usa `pcist_windows=100` trial per media,
`pcist_replicates=100` medie, `pcist_seed=42` e `pcist_max_level=2`.
L'API accetta altri interi positivi per trial e repliche, ma il notebook
scientifico corrente imposta entrambi a 100. Ogni replica richiede esattamente
il numero di trial richiesto: una selezione incompleta resta non disponibile.
Il campionamento preferisce trial disgiunti distribuiti sul segnale e usa
offset diadici quando necessario; semi per replica, finestre e sovrapposizioni
sono registrati nelle diagnostiche. Le repliche possono riusare trial o
interi insiemi di trial; il numero di insiemi distinti è registrato e non
si assume indipendenza fra repliche. Una media esattamente nulla per
cancellazione dei trial conserva il PCIst zero valido restituito dal core.
Errori di calcolo e risultati non finiti restano mancanti.

I risultati dello sweep sono in
`rest_results["diagnostics"]["temporal"]["groups"]["rest_pcist"]["baseline_sweep"]`,
con dettagli per ogni replica nella lista diagnostica `replicates`:

```python
pcist_diagnostics = rest_results["diagnostics"]["temporal"]["groups"]["rest_pcist"]
baseline_sweep = pcist_diagnostics["baseline_sweep"]
sweep_mean = baseline_sweep["mean"]     # Media aritmetica delle mediane delle singole repliche.
sweep_std = baseline_sweep["std"]       # SD campionaria di quelle stesse mediane, ddof=1.
```

Il CSV delle feature esporta `rest_pcist|mean` e `rest_pcist|std`; il JSON
conserva anche lo sweep. Nei metadati, `method_version` è `rest-selected-1.6`
per il risultato globale e `rest-pcist-3.2` nel gruppo diagnostico `rest_pcist`.
`std_ddof=1` è registrato nel gruppo e nel riepilogo esterno dello sweep.
La versione 3.2 conserva la media aritmetica e sostituisce con la SD campionaria
il precedente IQR tra repliche, senza mantenere un alias della vecchia chiave.
I riepiloghi della dispersione delle due versioni descrivono statistiche diverse.
I risultati precedenti su finestre singole non sono automaticamente
confrontabili con quelli su medie di trial: cambiano il segnale di ingresso
del core e il significato delle due feature PCIst. Per analisi omogenee occorre
rieseguire l'estrazione con la stessa versione e configurazione per i soggetti.

## Risultati

- `rest_results["metrics"]`: dizionario dei valori per soggetto, con chiavi
  esplicite per misura, banda e riferimento.
- `rest_results["diagnostics"]`: configurazione, controlli e motivi dei mancanti.
- `save=True`: salva `<sub>_REST_selected_features_summary.json` e
  `<sub>_REST_selected_features.csv` in `5.Extra/FE` e registra i risultati
  nel JSON dei parametri. Se FOOOF è eseguito, salva anche il CSV dei fit per canale.
- `save=False`: restituisce i risultati in memoria senza scrivere file.

L'estrazione lavora su copie del segnale ricevuto e non dipende dalle cartelle
di lavoro delle analisi precedenti.

## Provenienza e verifiche

Le implementazioni riprendono questi script della workspace di analisi
`ChatGPT/TMSpath` (indicati per tracciabilita, senza importarli a runtime):

- `work/rest_current_20261119/compute.py`: spettro, Lempel-Ziv e GC/TRGC.
- `work/rest_reviewed_<subject>_20261112/compute.py`: bande e integrazione della potenza.
- `work/analysis_dashboard/connectivity_compute.py`: ROI, finestre, riferimenti,
  connettivita e aggregazione PSI.
- `work/rest_temporal_features_20261120/temporal.py`: sei metriche temporali.
- `work/rest_microstates_20261120/microstates.py`, `prepare_subject`:
  preparazione del segnale per quelle sei metriche.
- `work/rest_pcist_pilot_20261119/pcist_windows.py`: campionamento e REST-PCIst.

Da questo repository, con le dipendenze scientifiche installate, i test sintetici
si eseguono con:

```bash
python -m unittest discover -s scripts/tests -p "test_rest_selected_*.py" -v
python -m unittest discover -s scripts/tests -p "test_rest_fooof_*.py" -v
```

I test verificano selezione, salvataggi, formule, conteggi, annotazioni BAD/EDGE
e conservazione del segnale in ingresso. I test FOOOF verificano inoltre
ponderazione delle finestre, separazione dei tratti e modalità legacy esplicita.
Non eseguono l'elaborazione dei soggetti.
