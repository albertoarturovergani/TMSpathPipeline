# REST · Profilo del report a 61 feature

Il notebook `20261209_REST_v1.ipynb` esegue il profilo `report61`. Il segnale di partenza è il FIF finale revisionato insieme ai corrispondenti parametri. Il profilo rilegge il file salvato per usare la stessa precisione numerica della matrice del report. Nessun valore proviene da un dataframe preesistente.

Il profilo `rest-selected-report61-20261217-hp01` imposta il passa-alto a 0,1 Hz sia prima della selezione dei canali e dell’ICA sia nel filtro finale. Il passa-basso finale resta a 45 Hz. Le 61 chiavi, il fit FOOOF, le bande di analisi e i parametri del PCIst restano invariati.

Per passare dal profilo del 15 dicembre a 0,5 Hz a questa versione, ripartire dalla registrazione originale in una nuova cartella di elaborazione. Un FIF già filtrato a 0,5 Hz non consente di recuperare le frequenze precedentemente attenuate. Ripetere la revisione se cambia la decomposizione ICA. Il profilo verifica il filtro dichiarato nei parametri e richiede un riferimento medio.

## Ripetere solo l’estrazione

Nella cartella scripts, con l'ambiente Python 3.12 del progetto, eseguire il comando di verifica sul file dei parametri del soggetto.

```powershell
python -m rest.rest61_from_fif "../data/SUB001/REST/processing/SUB001REST_pars.json"
```

Per aggiornare i risultati e le figure aggiungere `--save`. Prima della sostituzione il programma salva le versioni precedenti in `5.Extra/FE/report61_history/<id esecuzione>`. Il comando senza opzioni confronta le misure con il riepilogo esistente senza modificare i file. Il notebook salva direttamente i nuovi risultati.

## Protocollo

- Il segnale REST finale ha riferimento medio, filtro nominale 0,1–45 Hz e frequenza originale di 4096 Hz. I metadati del passa-alto del FIF possono differire dal valore nominale del filtro. Il profilo esclude i canali bad attivi, storici e interpolati.
- Le 27 misure spettrali usano Welch a 128 Hz, finestre Hamming da 512 campioni con sovrapposizione di 256, FFT da 1024 e griglia di 0,125 Hz. Il fit FOOOF fisso usa 1–40 Hz e PSD in µV²/Hz. La potenza relativa usa il totale 1–40 Hz. La potenza corretta integra PSD meno fondo aperiodico in scala lineare sui fit validi.
- La connettività comprende 20 valori di wPLI² debiased e modulo della coerenza immaginaria, con riferimento medio e CSD. Le cinque bande hanno estremi 1, 4, 8, 13, 30 e 40 Hz.
- Le 14 misure temporali e di complessità includono media e deviazione standard campionaria del PCIst globale e dei due lati, più Δ = media SX − media DX. Le 100 repliche, ognuna da 100 epoche, usano seed 42. A sinistra e a destra si considerano gli stessi intervalli e soltanto le coppie omologhe entrambe valide. I canali mediani restano nel globale. Lo sweep delle baseline viene salvato separatamente.
- Per la connettività servono dieci epoche valide da 8 s, con margini di 4 s a ciascuna estremità dei segmenti, e almeno un canale valido in ciascuna delle sei ROI. Se i requisiti mancano, il profilo mantiene le 61 chiavi e indica come mancanti le 20 misure di connettività. Il riepilogo riporta lo stato `partial` e il motivo in `diagnostics.connectivity.qc`. Restano disponibili le misure spettrali e temporali stimabili.
- L’assenza di picchi in una banda produce tre valori mancanti. I JSON contengono null, i CSV una cella vuota e i dataframe NaN.

Le chiavi in ordine e le versioni di riferimento sono in `rest/rest61_protocol.json`. Le dipendenze numeriche e la versione del codice PCIst vengono controllate prima dell’estrazione. Usare lo stesso ambiente e riavviare il kernel dopo aggiornamenti dei moduli. Cambiamenti al segnale, alla selezione delle componenti ICA, ai canali esclusi o alle annotazioni possono modificare i risultati. Un nuovo avvio dall’ASCII con scelte di revisione diverse non riproduce necessariamente i valori dello stesso soggetto.

## Risultati

`5.Extra/FE` contiene le due copie identiche del riepilogo, il CSV delle 61 feature, il CSV dei fit per canale, la configurazione, gli array spettrali NPZ e il dettaglio PCIst. Le figure di riepilogo, il pannello laterale e la provenienza sono nella cartella di processing. I grafici di controllo precedenti alla fase di estrazione conservano le proprie impostazioni.

I campi tecnici del dataframe non sono predittori. Le due sottochiavi principali dei file pandas e JSON nella cartella DECODING sono `preprocessing_features` ed `extracted_neural_features`. I file aggregati del report costituiscono una fotografia della coorte e non vengono sovrascritti quando si ricalcola un singolo soggetto.
