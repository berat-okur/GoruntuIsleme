// Hafta 14 - Görev 2: Kendi en yakın komşu sınıflandırıcımız ve cv::ml::KNearest
//
//   - Kendi k-NN'imiz geçen haftanın birleşik uzaklığı D ile çalışır
//     (renk: Bhattacharyya, LBP: Bhattacharyya, HOG: 1 - kosinüs, eşit ağırlık).
//   - Aynı k-NN, Öklid uzaklığıyla da çalıştırılır: cv::ml::KNearest de Öklid
//     kullandığı için iki gerçekleme tahmin tahmin karşılaştırılabilir.
//   - k = 1, 3, 5 için test doğruluğu, KNearest ile tahmin uyumu ve karışıklık matrisi.
//
// Çalıştırma (Hafta14 klasöründen, gorev_1'den sonra):
//   ./gorev_2/gorev_2 [veri_klasoru] [cikti_klasoru]

#include "../ortak/siniflandirma_ortak.hpp"

using namespace sn;

int main(int argc, char** argv) {
    const std::string cikti = ov::argVeya(argc, argv, 2, "sonuclar");
    Veri d = veriOku(cikti + "/oznitelikler.yml.gz");
    ov::Rapor r;
    r.satir("Hafta 14 - Gorev 2: kendi k-NN siniflandiricimiz ve cv::ml::KNearest");
    r.satir("============================================================");

    const cv::Mat X = matrisYap(d.egitimO, {0, 1, 2}), y = etiketYap(d.egitim);
    const cv::Mat Xt = matrisYap(d.testO, {0, 1, 2});
    const std::vector<int> gercek = etiketler(d.test);
    r.satir(fmt("Egitim: %d resim, test: %d resim, oznitelik boyutu %d (renk + LBP + HOG)", X.rows, Xt.rows, X.cols));
    r.satir("Kendi k-NN: test resminin butun egitim resimlerine uzakligi hesaplanir, en yakin k tanesinin");
    r.satir("cogunluk oyu alinir. Oylar esitse en yakin komsusu daha yakin olan sinif secilir.");

    // ---------------- Uzaklık matrisleri ----------------
    ov::Sure s1;
    UzaklikMatrisi Ud = birlesikUzaklikMatrisi(d);
    double msD = s1.ms();
    ov::Sure s2;
    UzaklikMatrisi Uo = oklidUzaklikMatrisi(Xt, X);
    double msO = s2.ms();

    // ---------------- cv::ml::KNearest ----------------
    auto knn = cv::ml::KNearest::create();
    knn->setAlgorithmType(cv::ml::KNearest::BRUTE_FORCE);
    knn->setIsClassifier(true);
    ov::Sure s3;
    knn->train(X, cv::ml::ROW_SAMPLE, y);
    double msKnnEgitim = s3.ms();

    r.satir("");
    r.satir(fmt("  %-34s %8s %8s %8s", "yontem", "k = 1", "k = 3", "k = 5"));
    std::map<std::string, std::vector<std::vector<int>>> tahminler;
    std::vector<int> kler = {1, 3, 5};
    for (int k : kler) {
        tahminler["D"].push_back(knnTahmin(Ud, d.egitim, k));
        tahminler["oklid"].push_back(knnTahmin(Uo, d.egitim, k));
        cv::Mat sonuc;
        knn->findNearest(Xt, k, sonuc);
        std::vector<int> t;
        for (int i = 0; i < sonuc.rows; ++i) t.push_back(cvRound(sonuc.at<float>(i)));
        tahminler["knearest"].push_back(t);
    }
    auto satir = [&](const std::string& ad, const std::string& anahtar) {
        std::string s = fmt("  %-34s", ad.c_str());
        for (size_t i = 0; i < kler.size(); ++i) s += fmt(" %7.1f%%", 100 * dogruluk(gercek, tahminler[anahtar][i]));
        r.satir(s);
    };
    satir("kendi k-NN, birlesik uzaklik D", "D");
    satir("kendi k-NN, Oklid", "oklid");
    satir("cv::ml::KNearest (Oklid)", "knearest");

    // Tahmin uyumu: kendi Öklid k-NN'imiz ile KNearest aynı tahmini mi veriyor?
    r.satir("");
    r.satir("Kendi Oklid k-NN'imiz ile cv::ml::KNearest'in tahmin uyumu (147 test resmi):");
    for (size_t i = 0; i < kler.size(); ++i) {
        const auto& a = tahminler["oklid"][i];
        const auto& b = tahminler["knearest"][i];
        int ayni = 0;
        std::vector<int> farkli;
        for (size_t j = 0; j < a.size(); ++j) {
            if (a[j] == b[j])
                ++ayni;
            else
                farkli.push_back(static_cast<int>(j));
        }
        std::string s = fmt("  k = %d: %d / %zu ayni", kler[i], ayni, a.size());
        for (int j : farkli) {
            // Fark varsa sebebi oy eşitliği mi? k komşunun oylarını yaz
            KnnKarar kk = knnKarar(Uo[j], d.egitim, kler[i]);
            std::string oy;
            for (int n : kk.komsular) oy += SINIFLAR[d.egitim[n].etiket].substr(0, 4) + " ";
            s += fmt("\n     test %d: kendi %s, KNearest %s, komsular: %s", j, SINIFLAR[a[j]].c_str(),
                     SINIFLAR[b[j]].c_str(), oy.c_str());
        }
        r.satir(s);
    }
    r.satir("  Farklar sadece oylarin esit oldugu durumlarda cikabilir: KNearest esitlikte kucuk etiket");
    r.satir("  numarasini secer, bizim gerceklememiz en yakin komsusu daha yakin olan sinifi secer.");

    // En iyi k (D için) karışıklık matrisi
    int enIyi = 0;
    for (size_t i = 1; i < kler.size(); ++i)
        if (dogruluk(gercek, tahminler["D"][i]) > dogruluk(gercek, tahminler["D"][enIyi])) enIyi = static_cast<int>(i);
    r.satir("");
    r.satir(fmt("Kendi k-NN (D), k = %d karisiklik matrisi:", kler[enIyi]));
    cv::Mat km = karisiklikMatrisi(gercek, tahminler["D"][enIyi]);
    karisiklikYaz(r, km);
    cv::imwrite(cikti + "/g2_karisiklik_kendi_knn_D.png",
                karisiklikCiz(km, fmt("kendi k-NN, birlesik uzaklik D, k = %d (dogruluk %.1f%%)", kler[enIyi],
                                      100 * dogruluk(gercek, tahminler["D"][enIyi]))));
    int enIyiK = 0;
    for (size_t i = 1; i < kler.size(); ++i)
        if (dogruluk(gercek, tahminler["knearest"][i]) > dogruluk(gercek, tahminler["knearest"][enIyiK]))
            enIyiK = static_cast<int>(i);
    r.satir("");
    r.satir(fmt("cv::ml::KNearest, k = %d karisiklik matrisi:", kler[enIyiK]));
    cv::Mat kk = karisiklikMatrisi(gercek, tahminler["knearest"][enIyiK]);
    karisiklikYaz(r, kk);
    cv::imwrite(cikti + "/g2_karisiklik_knearest.png",
                karisiklikCiz(kk, fmt("cv::ml::KNearest, k = %d (dogruluk %.1f%%)", kler[enIyiK],
                                      100 * dogruluk(gercek, tahminler["knearest"][enIyiK]))));

    // Parça parça D: hangi parça tek başına ne kadar ayırt edici?
    r.satir("");
    r.satir("D'nin parcalari tek basina (kendi k-NN, k = 1):");
    const char* parcaAd[3] = {"renk (Bhattacharyya)", "LBP (Bhattacharyya)", "HOG (1 - kosinus)"};
    for (int p = 0; p < 3; ++p) {
        UzaklikMatrisi U(d.test.size(), std::vector<double>(d.egitim.size()));
        for (size_t i = 0; i < d.test.size(); ++i)
            for (size_t j = 0; j < d.egitim.size(); ++j)
                U[i][j] = p == 2 ? 1.0 - ov::kosinus(d.testO[i].hog, d.egitimO[j].hog)
                                 : ov::bhattacharyya(d.testO[i].parca(p), d.egitimO[j].parca(p));
        r.satir(fmt("  %-22s %6.1f%%", parcaAd[p], 100 * dogruluk(gercek, knnTahmin(U, d.egitim, 1))));
    }

    r.satir("");
    r.satir("Sure (147 test x 344 egitim uzaklik hesabi):");
    r.satir(fmt("  birlesik uzaklik D : %.0f ms", msD));
    r.satir(fmt("  Oklid             : %.0f ms", msO));
    r.satir(fmt("  KNearest egitimi  : %.2f ms (sadece veriyi saklar)", msKnnEgitim));

    // Görev 4 için tahminler kaydedilir
    cv::FileStorage fs(cikti + "/g2_tahminler.yml", cv::FileStorage::WRITE);
    for (size_t i = 0; i < kler.size(); ++i) {
        fs << fmt("kendi_D_k%d", kler[i]) << tahminler["D"][i];
        fs << fmt("kendi_oklid_k%d", kler[i]) << tahminler["oklid"][i];
        fs << fmt("knearest_k%d", kler[i]) << tahminler["knearest"][i];
    }
    r.satir("");
    r.satir("Ciktilar: g2_rapor.txt, g2_karisiklik_kendi_knn_D.png, g2_karisiklik_knearest.png, g2_tahminler.yml");
    r.kaydet(cikti + "/g2_rapor.txt");
    return 0;
}
