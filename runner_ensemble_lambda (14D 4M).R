# =============================================================================
# PENELITIAN : Ensemble Sweep-Lambda untuk k-prototypes (jarak Huang)
#
# PERTANYAAN INTI
#   k-prototypes punya satu angka penyeimbang, lambda (λ), antara data numerik dan kategorikal.
#   Lebih baik (a) memilih SATU λ terbaik, atau (b) mencoba BANYAK λ lalu menggabungkan hasilnya?
#
# IDE
#   Jalankan k-prototypes berkali-kali dengan λ yang berbeda-beda (dan/atau data contoh yang berbeda),
#   lalu gabungkan semua hasil klasternya dengan "matriks co-association":
#   dua objek dianggap dekat jika sering berada di klaster yang sama.
#
# DUA KOMPONEN YANG DIUJI (ablation 2x2)
#   Sapu λ     : λ tiap anggota = λ0 x 10^u, u acak antara -1 dan +1   (λ0 = nilai bawaan clustMixType)
#   Subsampel  : tiap anggota dilatih pada 80% data, sisanya ditugaskan dengan predict
#
#   E00 = tanpa sapu λ, tanpa subsampel   (hanya ulang acak)
#   E0  = tanpa sapu λ, dengan subsampel
#   L   = dengan sapu λ, tanpa subsampel
#   E1  = dengan sapu λ, dengan subsampel   <-- METODE USULAN
#
# PEMBANDING
#   KP_default   : k-prototypes biasa dengan λ0
#   KP_selLambda : memilih SATU λ terbaik dari M fit yang SAMA dengan L (kriteria: silhouette Gower)
#   KAMILA       : metode mixed-type yang sudah mapan
#
# UJI UTAMA (Holm atas 3 uji)
#   P1: L  vs KP_selLambda   (menggabungkan lebih baik daripada memilih satu λ?)
#   P2: E1 vs E0             (sapu λ menambah manfaat pada ensemble subsampel?)
#   P3: E1 vs KP_default     (metode usulan vs k-prototypes biasa)
#   Uji lain dilaporkan sebagai eksploratori.
#
# PEMAKAIAN (taruh file ini di satu folder, lalu jalankan dari terminal)
#   Rscript runner_ensemble_lambda.R --seeds 20 --out hasil              # eksperimen utama
#   Rscript runner_ensemble_lambda.R --out hasil --analyze-only          # hanya statistik (dihitung ulang dari runs.csv + labels/)
#   Rscript runner_ensemble_lambda.R --sens --datasets penguins,mpg,salaries --seeds 5 --out hasil_sens
# Opsi lain: --datasets id1,id2   --cap 1200   --M 24
# Paket   : install.packages(c("clustMixType", "kamila", "cluster", "mclust"))
#
# METRIK: ARI (utama) dan NMI (= V-measure) memakai label kelas; silhouette Gower dan stabilitas antar-seed TIDAK memakai label.
# ATURAN: label kelas hanya dipakai untuk menghitung nilai (ARI/NMI), tidak untuk melatih atau memilih apa pun.
#         Metode yang gagal dicatat sebagai gagal (tidak diisi angka perkiraan).
# =============================================================================
suppressPackageStartupMessages({ library(clustMixType); library(cluster); library(mclust); library(kamila) })

# ----------------------------------------------------------------- argumen -----
baca_argumen <- function() {
  a <- commandArgs(trailingOnly = TRUE)
  o <- list(seeds = 20, out = "hasil", cap = 1200, M = 24, datasets = NULL, analyze_only = FALSE, sens = FALSE)
  i <- 1
  while (i <= length(a)) {
    if (a[i] %in% c("--analyze-only", "--sens")) { o[[if (a[i] == "--sens") "sens" else "analyze_only"]] <- TRUE; i <- i + 1; next }
    key <- sub("^--", "", a[i]); val <- a[i + 1]
    o[[key]] <- if (key %in% c("seeds", "cap", "M")) as.numeric(val) else if (key == "datasets") strsplit(val, ",")[[1]] else val
    i <- i + 2
  }
  o
}
OPT <- baca_argumen()

# Pengaturan terkunci
CFG <- list(M = OPT$M,        # jumlah anggota ensemble
            sub_frac = 0.8,   # porsi data untuk subsampel
            hw = 1,           # setengah-lebar sapu λ dalam log10  (λ = λ0 x 10^u, u dari -hw sampai +hw)
            nstart = 2)       # jumlah inisialisasi per fit

# ---------------------------------------------------------------- data ---------
# Daftar dataset (sumber: Rdatasets di GitHub dan dataset UCI Machine Learning)
registry_rd <- data.frame(
  id     = c("penguins","heart_mldata","heart_cleveland","mpg","cars93","salaries","chile","wage","cps1985","hsb2"),
  source = "rdatasets", uci_id = NA_character_,
  pkg    = c("datasets","MLDataR","CardioDataSets","ggplot2","MASS","carData","carData","ISLR","AER","openintro"),
  item   = c("penguins","heartdisease","heartdisease_tbl_df","mpg","Cars93","Salaries","Chile","Wage","CPS1985","hsb2"),
  path   = NA_character_,
  label  = c("species","HeartDisease","HeartDisease","class","Type","rank","vote","education","occupation","prog"),
  drop   = c("year","","","model","Manufacturer,Model,Make,Min.Price,Max.Price","","","logwage,region","","id"),
  num_cols = "", cat_cols = "", n_expected = NA_integer_, stringsAsFactors = FALSE)

# Dataset UCI (CC BY 4.0) sumber: data.csv resmi UCI: https://archive.ics.uci.edu/static/public/<uci_id>/data.csv
# Tipe kolom ditetapkan MENGIKUTI tabel variabel di halaman UCI.
#   n_expected = jumlah baris menurut UCI (dicek saat dimuat)
#   144 Statlog (German Credit Data)  Hofmann (1994)   DOI 10.24432/C5NC77
#   143 Statlog (Australian Credit)   Quinlan (1987)   DOI 10.24432/C59012
#    27 Credit Approval               Quinlan (1987)   DOI 10.24432/C5FS30
#   544 Estimation of Obesity Levels                   DOI 10.24432/C5H31Z  (77% data sintetis via SMOTE, label turunan BMI: catat di keterbatasan)
registry_uci <- data.frame(
  id     = c("german_credit", "australian_credit", "credit_approval", "obesity"),
  source = "uci", uci_id = c("144", "143", "27", "544"), pkg = NA_character_, item = NA_character_, path = NA_character_,
  label  = c("class", "A15", "A16", "NObeyesdad"), drop = "",
  num_cols = c("Attribute2,Attribute5,Attribute8,Attribute11,Attribute13,Attribute16,Attribute18",
               "A2,A3,A7,A10,A13,A14", "A2,A3,A8,A11,A14,A15", "Age,Height,Weight,FCVC,NCP,CH2O,FAF,TUE"),
  cat_cols = c("Attribute1,Attribute3,Attribute4,Attribute6,Attribute7,Attribute9,Attribute10,Attribute12,Attribute14,Attribute15,Attribute17,Attribute19,Attribute20",
               "A1,A4,A5,A6,A8,A9,A11,A12", "A1,A4,A5,A6,A7,A9,A10,A12,A13",
               "Gender,family_history_with_overweight,FAVC,CAEC,SMOKE,SCC,CALC,MTRANS"),
  n_expected = c(1000L, 690L, 690L, 2111L), stringsAsFactors = FALSE)
registry <- rbind(registry_rd, registry_uci)

muat_data <- function(r, cache) {
  dir.create(cache, showWarnings = FALSE, recursive = TRUE)
  if (r$source == "rdatasets") {
    f <- file.path(cache, paste0(r$pkg, "__", r$item, ".csv"))
    if (!file.exists(f)) download.file(sprintf("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/%s/%s.csv", r$pkg, r$item),
                                       f, quiet = TRUE, mode = "wb")
  } else if (r$source == "uci") {
    f <- file.path(cache, paste0("uci_", r$uci_id, ".csv"))
    if (!file.exists(f)) download.file(sprintf("https://archive.ics.uci.edu/static/public/%s/data.csv", r$uci_id), f, quiet = TRUE, mode = "wb")
  } else f <- r$path
  d <- read.csv(f, stringsAsFactors = FALSE, na.strings = c("NA", "", "?"), check.names = FALSE)
  if (!r$label %in% names(d)) stop(sprintf("kolom label '%s' tidak ada. Kolom tersedia: %s", r$label, paste(names(d), collapse = ", ")))
  if (!is.na(r$n_expected) && nrow(d) != r$n_expected)
    warning(sprintf("%s: jumlah baris %d tidak sama dengan yang tertulis di UCI (%d)", r$id, nrow(d), r$n_expected))
  d
}

# Aturan pembersihan data:
#  - tipe kolom: jika num_cols/cat_cols diisi, ikuti itu; jika tidak, kolom angka dengan <= 10 nilai unik dianggap kategorikal; teks/logis dianggap kategorikal
#  - kolom dengan > 20% data kosong dibuang; baris dengan data kosong dibuang
#  - kolom konstan atau kategori > 20 level dibuang; kelas dengan < 10 baris dibuang
#  - jika baris > cap: ambil sampel acak (seed tetap)
siapkan <- function(raw, label, drop, cap, seed_data, num_cols = "", cat_cols = "") {
  buang <- c("rownames", "X", trimws(strsplit(drop, ",")[[1]]))
  raw <- raw[, setdiff(names(raw), buang), drop = FALSE]
  y <- raw[[label]]; X <- raw[, setdiff(names(raw), label), drop = FALSE]; n_raw <- nrow(raw)
  pisah <- function(z) { z <- trimws(strsplit(z, ",")[[1]]); z[nzchar(z)] }
  nc <- pisah(num_cols); cc <- pisah(cat_cols); salah <- setdiff(c(nc, cc), names(X))
  if (length(salah)) stop("kolom tidak ditemukan: ", paste(salah, collapse = ", "))
  for (j in names(X)) { v <- X[[j]]
    X[[j]] <- if (j %in% nc) as.numeric(v) else if (j %in% cc) factor(v)                       # tipe eksplisit (dari tabel variabel sumber)
              else if (is.numeric(v)) { if (length(unique(na.omit(v))) > 10) as.numeric(v) else factor(v) } else factor(v)   # aturan bawaan
  }
  X <- X[, colMeans(is.na(X)) <= 0.20, drop = FALSE]
  ok <- complete.cases(X) & !is.na(y); X <- X[ok, , drop = FALSE]; y <- y[ok]; n_lengkap <- nrow(X)
  m <- y %in% names(which(table(y) >= 10)); X <- X[m, , drop = FALSE]; y <- y[m]
  for (j in names(X)) if (is.factor(X[[j]])) X[[j]] <- droplevels(X[[j]])
  jelek <- vapply(X, function(v) length(unique(v)) < 2 || (is.factor(v) && nlevels(v) > 20), logical(1)); X <- X[, !jelek, drop = FALSE]
  if (nrow(X) > cap) { set.seed(seed_data); s <- sample.int(nrow(X), cap); X <- X[s, , drop = FALSE]; y <- y[s] }
  rownames(X) <- NULL; isn <- vapply(X, is.numeric, logical(1))
  list(df = X, y = as.integer(factor(y)), k = length(unique(y)), p_num = sum(isn), p_cat = sum(!isn), n_raw = n_raw, n_lengkap = n_lengkap)
}

# ---------------------------------------------------------------- nilai --------
nmi <- function(a, b) {
  tab <- table(a, b); n <- sum(tab); pij <- tab / n; pi <- rowSums(pij); pj <- colSums(pij); nz <- pij > 0
  mi <- sum(pij[nz] * log(pij[nz] / outer(pi, pj)[nz]))
  ha <- -sum(pi[pi > 0] * log(pi[pi > 0])); hb <- -sum(pj[pj > 0] * log(pj[pj > 0]))
  if (ha + hb == 0) 1 else 2 * mi / (ha + hb)
}
nilai <- function(y, lab) c(ARI = adjustedRandIndex(y, lab), NMI = nmi(y, lab))

# ------------------------------------------------------- inti metode ----------
# Membuat M anggota ensemble. sapu_lambda dan subsampel mengatur dua komponen yang diuji.
buat_anggota <- function(df, k, seed, sapu_lambda, subsampel, M = CFG$M, hw = CFG$hw) {
  n <- nrow(df); lam0 <- lambdaest(df, verbose = FALSE); L <- matrix(0L, n, M)
  for (m in seq_len(M)) {
    set.seed(seed * 1000 + m)
    lam <- lam0 * (if (sapu_lambda) 10^runif(1, -hw, hw) else 1)
    idx <- if (subsampel) sort(sample.int(n, ceiling(CFG$sub_frac * n))) else seq_len(n)
    fit <- kproto(df[idx, , drop = FALSE], k = k, lambda = lam, type = "huang", nstart = CFG$nstart, verbose = FALSE)
    lab <- integer(n); lab[idx] <- as.integer(fit$cluster)
    if (subsampel) lab[-idx] <- as.integer(predict(fit, df[-idx, , drop = FALSE])$cluster)
    L[, m] <- lab
  }
  L
}

# Menggabungkan banyak hasil klaster: co-association = proporsi anggota yang menaruh dua objek di klaster yang sama
gabung <- function(L, k) {
  n <- nrow(L); C <- matrix(0, n, n)
  for (m in seq_len(ncol(L))) C <- C + outer(L[, m], L[, m], "==")
  cutree(hclust(as.dist(1 - C / ncol(L)), method = "average"), k = k)
}

# Memilih SATU hasil terbaik dari anggota yang sama (kriteria: silhouette dengan jarak Gower)
pilih_satu <- function(L, Dg) {
  s <- apply(L, 2, function(l) if (length(unique(l)) > 1) mean(silhouette(l, dmatrix = Dg)[, "sil_width"]) else -Inf)
  L[, which.max(s)]
}

# --------------------------------------------------------------- pembanding ----
kp_biasa <- function(df, k, seed) { set.seed(seed)
  as.integer(kproto(df, k = k, lambda = lambdaest(df, verbose = FALSE), type = "huang", nstart = 10, verbose = FALSE)$cluster) }
kamila_dasar <- function(df, k, seed) { set.seed(seed); isn <- vapply(df, is.numeric, logical(1))
  as.integer(kamila(conVar = as.data.frame(scale(df[, isn, drop = FALSE])), catFactor = df[, !isn, drop = FALSE],
                    numClust = k, numInit = 10)$finalMemb) }

METODE <- c("KP_default", "KP_selLambda", "KAMILA", "E00", "E0", "L", "E1")

jalankan_satu <- function(ds, seed, Dg) {
  df <- ds$df; y <- ds$y; k <- ds$k; baris <- list(); labs <- list()
  catat <- function(metode, lab, waktu, status = "ok", catatan = "") {
    sc <- if (status == "ok") nilai(y, lab) else c(ARI = NA_real_, NMI = NA_real_)
    # silhouette dengan jarak Gower (tanpa label kelas; jarak sama untuk semua metode)
    sil <- if (status == "ok" && length(unique(lab)) > 1) mean(silhouette(as.integer(factor(lab)), dmatrix = Dg)[, "sil_width"]) else NA_real_
    if (status == "ok") labs[[metode]] <<- lab
    baris[[length(baris) + 1]] <<- data.frame(dataset = ds$id, seed = seed, method = metode, ARI = sc[["ARI"]], NMI = sc[["NMI"]],
                                              silhouette_gower = sil, time_sec = waktu, status = status, note = catatan, stringsAsFactors = FALSE)
  }
  coba <- function(metode, ekspresi) {
    t0 <- proc.time()[[3]]; r <- tryCatch(ekspresi(), error = function(e) e); t <- proc.time()[[3]] - t0
    if (inherits(r, "error")) catat(metode, NULL, t, "gagal", substr(conditionMessage(r), 1, 80)) else catat(metode, r, t)
  }
  coba("KP_default", function() kp_biasa(df, k, seed))
  coba("KAMILA",     function() kamila_dasar(df, k, seed))
  coba("E00", function() gabung(buat_anggota(df, k, seed, FALSE, FALSE), k))
  coba("E0",  function() gabung(buat_anggota(df, k, seed, FALSE, TRUE),  k))
  coba("E1",  function() gabung(buat_anggota(df, k, seed, TRUE,  TRUE),  k))
  # L dan KP_selLambda memakai anggota yang SAMA (M fit yang sama); beda hanya cara memakainya
  t0 <- proc.time()[[3]]; AL <- tryCatch(buat_anggota(df, k, seed, TRUE, FALSE), error = function(e) e); tA <- proc.time()[[3]] - t0
  if (inherits(AL, "error")) { catat("L", NULL, tA, "gagal", substr(conditionMessage(AL), 1, 80)); catat("KP_selLambda", NULL, tA, "gagal", "anggota L gagal")
  } else {
    coba("L", function() gabung(AL, k)); baris[[length(baris)]]$time_sec <- baris[[length(baris)]]$time_sec + tA
    coba("KP_selLambda", function() pilih_satu(AL, Dg)); baris[[length(baris)]]$time_sec <- baris[[length(baris)]]$time_sec + tA
  }
  list(runs = do.call(rbind, baris), labs = labs)
}

# --------------------------------------------------------------- statistik -----
rank_biserial <- function(d) { d <- d[d != 0]; if (!length(d)) return(0); r <- rank(abs(d)); (sum(r[d > 0]) - sum(r[d < 0])) / sum(r) }

bandingkan <- function(M, pasangan, keluarga) {
  hasil <- do.call(rbind, lapply(pasangan, function(p) { d <- M[, p[1]] - M[, p[2]]
    wt <- suppressWarnings(wilcox.test(M[, p[1]], M[, p[2]], paired = TRUE, exact = FALSE))
    data.frame(keluarga = keluarga, A = p[1], B = p[2], n_dataset = length(d), selisih_rata2 = mean(d), selisih_median = median(d),
               menang = sum(d > 0), seri = sum(d == 0), kalah = sum(d < 0), p_mentah = wt$p.value, effect_rank_biserial = rank_biserial(d)) }))
  hasil$p_holm <- p.adjust(hasil$p_mentah, "holm"); hasil
}

# Stabilitas antar-seed (tanpa label): rata-rata ARI antara hasil klaster dari seed yang berbeda pada data yang sama.
# Makin tinggi = metode makin konsisten (tidak bergantung pada keberuntungan seed).
hitung_stabilitas <- function(out, ok) {
  hasil <- list()
  for (d in unique(ok$dataset)) {
    seeds <- sort(unique(ok$seed[ok$dataset == d]))
    L <- lapply(seeds, function(s) { f <- file.path(out, "labels", sprintf("%s__seed%d.rds", d, s)); if (file.exists(f)) readRDS(f) else NULL })
    for (m in METODE) {
      labs <- Filter(Negate(is.null), lapply(L, function(x) x[[m]]))
      if (length(labs) < 2) next
      a <- apply(combn(length(labs), 2), 2, function(p) adjustedRandIndex(labs[[p[1]]], labs[[p[2]]]))
      hasil[[length(hasil) + 1]] <- data.frame(dataset = d, method = m, stabilitas = mean(a), n_pasangan = length(a))
    }
  }
  if (length(hasil)) do.call(rbind, hasil) else NULL
}

matriks <- function(df, kol) { M <- tapply(df[[kol]], list(df$dataset, df$method), mean, na.rm = TRUE); M[, intersect(METODE, colnames(M)), drop = FALSE] }
PRIMER <- list(c("L","KP_selLambda"), c("E1","E0"), c("E1","KP_default"))

analisis <- function(out) {
  runs <- read.csv(file.path(out, "runs.csv"), stringsAsFactors = FALSE); ok <- runs[runs$status == "ok", ]
  stab <- hitung_stabilitas(out, ok); if (!is.null(stab)) write.csv(stab, file.path(out, "stabilitas_antar_seed.csv"), row.names = FALSE)
  rm <- function(kol) tapply(ok[[kol]], ok$method, mean, na.rm = TRUE)
  ring <- data.frame(method = METODE, ARI = rm("ARI")[METODE], NMI = rm("NMI")[METODE], silhouette_gower = rm("silhouette_gower")[METODE],
                     stabilitas = if (is.null(stab)) NA else tapply(stab$stabilitas, stab$method, mean)[METODE], waktu_detik = rm("time_sec")[METODE], row.names = NULL)
  write.csv(ring, file.path(out, "ringkasan_metode.csv"), row.names = FALSE)
  ds <- aggregate(cbind(ARI, NMI, silhouette_gower) ~ dataset + method, ok, function(v) c(rata2 = mean(v, na.rm = TRUE), sd = sd(v, na.rm = TRUE)), na.action = na.pass)
  write.csv(do.call(data.frame, ds), file.path(out, "ringkasan_per_dataset.csv"), row.names = FALSE)
  M <- matriks(ok, "ARI"); M <- M[complete.cases(M), , drop = FALSE]; write.csv(round(M, 4), file.path(out, "ari_dataset_x_metode.csv"))
  info <- data.frame(dataset = rownames(M), ARI_maks_antar_metode = apply(M, 1, max), ARI_rata2_semua_metode = rowMeans(M))
  info$label_informatif_posthoc <- info$ARI_maks_antar_metode >= 0.05; write.csv(info, file.path(out, "informativitas_label.csv"), row.names = FALSE)
  sink(file.path(out, "laporan_statistik.txt"))
  cat("Jumlah dataset lengkap yang dipakai (unit statistik = dataset):", nrow(M), "
")
  cat("Jumlah run gagal per metode:\n"); print(table(factor(runs$method[runs$status != "ok"], levels = METODE)))
  cat("\nRINGKASAN SEMUA METRIK (rata-rata antar run; lebih tinggi lebih baik kecuali waktu):\n"); print(format(ring, digits = 3), row.names = FALSE)
  cat("\nCatatan: KP_selLambda memilih lambda dengan silhouette Gower itu sendiri, sehingga silhouette-nya cenderung menguntungkan metode ini.\n")
  cat("\nInformativitas label per dataset (ARI maksimum antar metode; < 0.05 = label hampir tidak sejalan dengan klaster mana pun):\n"); print(format(info, digits = 3), row.names = FALSE)
  if (nrow(M) >= 5 && all(c("KP_selLambda","L","E0","E1","KP_default") %in% colnames(M))) {
    cat("\n=== METRIK UTAMA: ARI ===\nUji Friedman:\n"); print(friedman.test(as.matrix(M)))
    cat("\nPeringkat rata-rata (1 = terbaik):\n"); print(round(sort(colMeans(t(apply(-M, 1, rank)))), 3))
    utama <- bandingkan(M, PRIMER, "utama_ARI")
    lain  <- bandingkan(M, Filter(function(p) all(p %in% colnames(M)),
                         list(c("E1","L"), c("E1","KAMILA"), c("L","E00"), c("E0","E00"), c("E1","KP_selLambda"), c("L","KP_default"))), "eksploratori_ARI")
    hs <- rbind(utama, lain)
    # metrik pendamping: uji yang sama pada 3 perbandingan utama, Holm dihitung dalam tiap metrik
    for (kol in c("NMI", "silhouette_gower")) { Mk <- matriks(ok, kol); Mk <- Mk[complete.cases(Mk), , drop = FALSE]
      if (nrow(Mk) >= 5) { hs <- rbind(hs, bandingkan(Mk, PRIMER, paste0("pendamping_", kol))); write.csv(round(Mk, 4), file.path(out, paste0(kol, "_dataset_x_metode.csv"))) } }
    if (!is.null(stab)) { Ms <- matriks(stab, "stabilitas"); Ms <- Ms[complete.cases(Ms), , drop = FALSE]
      if (nrow(Ms) >= 5) { hs <- rbind(hs, bandingkan(Ms, PRIMER, "pendamping_stabilitas")); write.csv(round(Ms, 4), file.path(out, "stabilitas_dataset_x_metode.csv")) } }
    # post hoc (eksploratori, bukan uji utama): hanya dataset dengan label yang informatif
    Mi <- M[apply(M, 1, max) >= 0.05, , drop = FALSE]
    if (nrow(Mi) >= 5) hs <- rbind(hs, bandingkan(Mi, PRIMER, "posthoc_label_informatif_ARI"))
    write.csv(hs, file.path(out, "uji_perbandingan.csv"), row.names = FALSE)
    cat("\nUji berpasangan Wilcoxon (unit = dataset). Holm dihitung terpisah per keluarga (kolom 'keluarga'):\n"); print(format(hs, digits = 3))
    abl <- data.frame(sapu_lambda = c("tidak","tidak","ya","ya"), subsampel = c("tidak","ya","tidak","ya"),
                      metode = c("E00","E0","L","E1"), ARI_rata2 = colMeans(M[, c("E00","E0","L","E1")]))
    write.csv(abl, file.path(out, "ablation_2x2.csv"), row.names = FALSE); cat("\nAblation 2x2 (ARI rata-rata antar dataset):\n"); print(abl, row.names = FALSE)
  } else cat("\nDataset belum cukup untuk uji (butuh minimal 5 dataset lengkap).\n")
  sink()
  pdf(file.path(out, "gambar_metrik_per_metode.pdf"), width = 10, height = 7); par(mfrow = c(2, 2), mar = c(5, 4, 3, 1))
  boxplot(M, ylab = "ARI rata-rata per dataset", main = "ARI"); abline(h = 0, lty = 3)
  boxplot(matriks(ok, "NMI"), ylab = "NMI rata-rata per dataset", main = "NMI")
  boxplot(matriks(ok, "silhouette_gower"), ylab = "silhouette Gower", main = "Silhouette Gower (tanpa label)")
  if (!is.null(stab)) boxplot(matriks(stab, "stabilitas"), ylab = "ARI antar-seed", main = "Stabilitas antar-seed (tanpa label)")
  dev.off()
  invisible(M)
}

# ------------------------------------------------------- analisis sensitivitas ---
# Hanya metode usulan (E1). Variasi: setengah-lebar λ (hw) dan jumlah anggota (M). Semua hasil dilaporkan.
sensitivitas <- function(ids, out) {
  dir.create(out, showWarnings = FALSE, recursive = TRUE); grid <- rbind(data.frame(hw = c(0.5, 1, 1.5), M = 24), data.frame(hw = 1, M = c(12, 48)))
  f <- file.path(out, "sensitivitas.csv"); if (file.exists(f)) file.remove(f)
  for (id in ids) {
    r <- registry[registry$id == id, ]; pr <- siapkan(muat_data(r, file.path(out, "data_cache")), r$label, r$drop, OPT$cap, 2026 + match(id, registry$id), r$num_cols, r$cat_cols)
    cat(sprintf("[sens] %s (n=%d)\n", id, nrow(pr$df))); flush.console()
    for (s in seq_len(OPT$seeds)) for (g in seq_len(nrow(grid))) {
      t0 <- proc.time()[[3]]; lab <- gabung(buat_anggota(pr$df, pr$k, s, TRUE, TRUE, M = grid$M[g], hw = grid$hw[g]), pr$k)
      sc <- nilai(pr$y, lab)
      write.table(data.frame(dataset = id, seed = s, hw = grid$hw[g], M = grid$M[g], ARI = sc[["ARI"]], NMI = sc[["NMI"]], time_sec = proc.time()[[3]] - t0),
                  f, sep = ",", row.names = FALSE, col.names = !file.exists(f), append = file.exists(f))
    }
  }
  d <- read.csv(f); ring <- aggregate(cbind(ARI, NMI, time_sec) ~ hw + M, d, mean); write.csv(ring, file.path(out, "sensitivitas_ringkasan.csv"), row.names = FALSE)
  pdf(file.path(out, "gambar_sensitivitas.pdf"), width = 9, height = 4); par(mfrow = c(1, 2))
  a <- ring[ring$M == 24, ]; plot(a$hw, a$ARI, type = "b", xlab = "setengah-lebar sapu λ (log10)", ylab = "ARI rata-rata", main = "Sensitivitas lebar λ (M=24)")
  b <- ring[ring$hw == 1, ]; plot(b$M, b$ARI, type = "b", xlab = "jumlah anggota M", ylab = "ARI rata-rata", main = "Sensitivitas M (lebar=1)"); dev.off()
  print(ring)
}

# ------------------------------------------------------------------ utama -----
main <- function() {
  out <- OPT$out; dir.create(out, showWarnings = FALSE, recursive = TRUE)
  if (OPT$sens) { sensitivitas(if (is.null(OPT$datasets)) registry$id[1:3] else OPT$datasets, out); return(invisible()) }
  if (OPT$analyze_only) { analisis(out); return(invisible()) }
  reg <- registry; if (!is.null(OPT$datasets)) reg <- registry[registry$id %in% OPT$datasets, ]
  write.csv(registry, file.path(out, "daftar_dataset.csv"), row.names = FALSE)
  writeLines(capture.output(print(OPT), print(CFG)), file.path(out, "pengaturan.txt"))
  writeLines(capture.output(sessionInfo()), file.path(out, "sessionInfo.txt")); writeLines(as.character(seq_len(OPT$seeds)), file.path(out, "daftar_seed.txt"))
  f_runs <- file.path(out, "runs.csv"); info <- list(); dir.create(file.path(out, "labels"), showWarnings = FALSE)
  if (file.exists(f_runs) && !"silhouette_gower" %in% names(read.csv(f_runs, nrows = 1)))
    stop("runs.csv di folder '", out, "' berasal dari versi lama (tanpa silhouette/label). Gunakan --out dengan nama folder baru.")
  selesai <- if (file.exists(f_runs)) { d <- read.csv(f_runs); unique(paste(d$dataset, d$seed)) } else character(0)
  for (i in seq_len(nrow(reg))) {
    r <- reg[i, ]; cat(sprintf("\n[%s] dataset %s\n", format(Sys.time(), "%H:%M:%S"), r$id)); flush.console()
    pr <- tryCatch(siapkan(muat_data(r, file.path(out, "data_cache")), r$label, r$drop, OPT$cap, 2026 + match(r$id, registry$id), r$num_cols, r$cat_cols),
                   error = function(e) { cat("  GAGAL memuat:", conditionMessage(e), "\n"); NULL })
    if (is.null(pr)) next
    if (pr$p_num < 2 || pr$p_cat < 1 || pr$k < 2) { cat("  dilewati (butuh >=2 numerik, >=1 kategorikal, >=2 kelas)\n"); next }
    ds <- c(list(id = r$id), pr)
    info[[r$id]] <- data.frame(dataset = r$id, n = nrow(pr$df), k = pr$k, p_numerik = pr$p_num, p_kategorikal = pr$p_cat, n_awal = pr$n_raw, n_lengkap = pr$n_lengkap)
    Dg <- as.matrix(daisy(pr$df, metric = "gower"))
    for (s in seq_len(OPT$seeds)) {
      if (paste(r$id, s) %in% selesai) next
      res <- jalankan_satu(ds, s, Dg); hasil <- res$runs
      saveRDS(res$labs, file.path(out, "labels", sprintf("%s__seed%d.rds", r$id, s)))
      write.table(hasil, f_runs, sep = ",", row.names = FALSE, col.names = !file.exists(f_runs), append = file.exists(f_runs), qmethod = "double")
      cat(sprintf("  seed %d selesai | ARI: E1=%.3f L=%.3f KP_selLambda=%.3f KP_default=%.3f\n", s,
                  hasil$ARI[hasil$method == "E1"], hasil$ARI[hasil$method == "L"], hasil$ARI[hasil$method == "KP_selLambda"], hasil$ARI[hasil$method == "KP_default"])); flush.console()
    }
  }
  if (length(info)) write.csv(do.call(rbind, info), file.path(out, "info_dataset.csv"), row.names = FALSE)
  if (file.exists(f_runs)) analisis(out)
}
AUTO_RUN <- FALSE  # set FALSE kalau hanya ingin memuat fungsi
if (isTRUE(AUTO_RUN)) main()
