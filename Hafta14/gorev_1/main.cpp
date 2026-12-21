// Hafta 14 - Görev 1: Veri hazırlama ve öznitelik matrisi
//
//   1. Caltech-101'den 5 sınıf (airplanes, Motorbikes, watch, bonsai, butterfly),
//      her sınıftan en fazla 100 resim rastgele seçilir (tohum = 42).
//   2. Her sınıf kendi içinde %70 eğitim / %30 test olarak ayrılır (sınıf oranları korunur).
//      Bölme sonuclar/bolunme.csv dosyasına yazılır; eğitim ve test kümelerinin
//      kesişmediği program içinde kontrol edilir.
//   3. Her resim 128 x 128'e getirilir; geçen haftanın renk (H-S), LBP ve HOG
//      öznitelikleri çıkarılır, her parça L2 normalize edilip uç uca eklenir.
//   4. Satırları resimlere karşılık gelen CV_32F öznitelik matrisi ve CV_32S etiket
//      vektörü kurulur; parçalar sonuclar/oznitelikler.yml.gz dosyasına yazılır.
//
// Çalıştırma (Hafta14 klasöründen):
//   ./gorev_1/gorev_1 [veri_klasoru] [cikti_klasoru]
//   varsayılan: veri/caltech-101/101_ObjectCategories  sonuclar

#include "../ortak/siniflandirma_ortak.hpp"

using namespace sn;

int main(int argc, char** argv) {
    const std::string veri = veriKlasoru(argc, argv);
    const std::string cikti = ov::argVeya(argc, argv, 2, "sonuclar");
    ov::klasorHazirla(cikti);
    ov::Rapor r;
    r.satir("Hafta 14 - Gorev 1: veri hazirlama ve oznitelik matrisi");
    r.satir("============================================================");

    // ---------------- 1-2. Seçim ve bölme ----------------
    std::vector<Resim> tum = veriSecVeBol(veri);
    bolunmeKaydet(cikti + "/bolunme.csv", tum);

    Veri d;
    for (const auto& x : tum) (x.egitim ? d.egitim : d.test).push_back(x);

    r.satir(fmt("Tohum (seed): %u, egitim orani: %.0f%%, sinif basina en fazla %d resim", TOHUM, 100 * EGITIM_ORANI,
                SINIF_BASINA_EN_FAZLA));
    r.satir("");
    r.satir(fmt("  %-12s %9s %8s %8s %8s %10s", "sinif", "klasorde", "secilen", "egitim", "test", "test orani"));
    int topE = 0, topT = 0;
    for (int s = 0; s < static_cast<int>(SINIFLAR.size()); ++s) {
        int klasor = 0;
        for (const auto& e : std::filesystem::directory_iterator(veri + "/" + SINIFLAR[s]))
            klasor += e.path().extension() == ".jpg";
        int ne = 0, nt = 0;
        for (const auto& x : tum)
            if (x.etiket == s) (x.egitim ? ne : nt)++;
        topE += ne;
        topT += nt;
        r.satir(fmt("  %-12s %9d %8d %8d %8d %9.1f%%", SINIFLAR[s].c_str(), klasor, ne + nt, ne, nt,
                    100.0 * nt / (ne + nt)));
    }
    r.satir(fmt("  %-12s %9s %8d %8d %8d %9.1f%%", "toplam", "", topE + topT, topE, topT, 100.0 * topT / (topE + topT)));

    // Test resimlerinin eğitimde kullanılmadığının kontrolü
    std::set<std::string> egitimYollari;
    for (const auto& x : d.egitim) egitimYollari.insert(x.yol);
    int ortak = 0;
    for (const auto& x : d.test) ortak += egitimYollari.count(x.yol);
    r.satir("");
    r.satir(fmt("Egitim ve test kumelerinde ortak resim sayisi: %d (0 olmali)", ortak));
    CV_Assert(ortak == 0);
    r.satir("Test resimleri sadece tahminde kullanilir (Gorev 2 k-NN ve Gorev 4). Egitimin hicbir asamasinda");
    r.satir("(trainAuto capraz dogrulamasi, parametre secimi, normalizasyon) test resmi yoktur:");
    r.satir("normalizasyon her resmin kendi vektorunu kullanir, kume istatistigi gerektirmez.");

    // ---------------- 3. Öznitelikler ----------------
    ov::Sure sure;
    auto cikar = [&](const std::vector<Resim>& v, std::vector<Oznitelik>& o) {
        for (const auto& x : v) o.push_back(oznitelikCikar(ov::oku(veri + "/" + x.yol)));
    };
    cikar(d.egitim, d.egitimO);
    cikar(d.test, d.testO);
    double ms = sure.ms();
    veriKaydet(cikti + "/oznitelikler.yml.gz", d);

    // ---------------- 4. Matris ve etiket vektörü ----------------
    cv::Mat X = matrisYap(d.egitimO, {0, 1, 2}), y = etiketYap(d.egitim);
    cv::Mat Xt = matrisYap(d.testO, {0, 1, 2}), yt = etiketYap(d.test);
    auto tur = [](const cv::Mat& m) { return m.type() == CV_32F ? "CV_32F" : (m.type() == CV_32S ? "CV_32S" : "?"); };
    CV_Assert(X.type() == CV_32F && y.type() == CV_32S && X.rows == y.rows);

    r.satir("");
    r.satir("Oznitelikler (her resim once 128 x 128'e getirilir):");
    r.satir(fmt("  renk : HSV H-S histogrami 8 x 8                       %5zu boyut", d.egitimO[0].renk.size()));
    r.satir(fmt("  LBP  : riu2 P=8 R=1, Gauss s=2, 4 x 4 izgara x 10 kod   %5zu boyut", d.egitimO[0].lbp.size()));
    r.satir(fmt("  HOG  : 128x128 pencere, 16x16 hucre, 2x2 blok, 9 sele    %5zu boyut", d.egitimO[0].hog.size()));
    r.satir("  Her parca L2 normalize edilir, 1/sqrt(3) ile carpilip uc uca eklenir (satir uzunlugu 1).");
    r.satir(fmt("  Oznitelik cikarma: %d resim, %.0f ms (resim basina %.1f ms)", topE + topT, ms, ms / (topE + topT)));
    r.satir("");
    r.satir(fmt("Egitim oznitelik matrisi : %d x %d, %s", X.rows, X.cols, tur(X)));
    r.satir(fmt("Egitim etiket vektoru    : %d x %d, %s", y.rows, y.cols, tur(y)));
    r.satir(fmt("Test oznitelik matrisi   : %d x %d, %s", Xt.rows, Xt.cols, tur(Xt)));
    r.satir(fmt("Test etiket vektoru      : %d x %d, %s", yt.rows, yt.cols, tur(yt)));
    double n0 = cv::norm(X.row(0));
    r.satir(fmt("Ornek: egitim satiri 0 = %s, etiket %d (%s), |satir| = %.4f", d.egitim[0].yol.c_str(), y.at<int>(0),
                SINIFLAR[y.at<int>(0)].c_str(), n0));

    // ---------------- Görseller ----------------
    // Her sınıftan 6 eğitim resmi
    std::vector<cv::Mat> ornek;
    for (int s = 0; s < static_cast<int>(SINIFLAR.size()); ++s) {
        int say = 0;
        for (const auto& x : d.egitim)
            if (x.etiket == s && say < 6) {
                cv::Mat m;
                cv::resize(ov::oku(veri + "/" + x.yol), m, {BOYUT, BOYUT}, 0, 0, cv::INTER_AREA);
                ornek.push_back(ov::baslikEkle(m, say == 0 ? SINIFLAR[s] : " ", 0.5));
                ++say;
            }
    }
    cv::imwrite(cikti + "/g1_ornekler.png", ov::panel(ornek, 6, 150, 160));

    // Bir resmin öznitelikleri: 128x128 resim, LBP kodları, HOG hücreleri
    {
        cv::Mat m;
        cv::resize(ov::oku(veri + "/" + d.egitim[0].yol), m, {BOYUT, BOYUT}, 0, 0, cv::INTER_AREA);
        cv::Mat gri = ov::griYap(m), lg, kod;
        cv::GaussianBlur(gri, lg, {0, 0}, 2.0);
        ov::lbpUniform(lg, 8, 1.0).convertTo(kod, CV_8U, 255.0 / 9);
        cv::applyColorMap(kod, kod, cv::COLORMAP_JET);
        cv::Mat hogG = ov::hogCiz(ov::hogHesapla(gri, hogAyari()), 9, 16);
        cv::Mat hs;
        cv::resize(ov::vektorMat(ov::renkHistHS(m, 8, 8)).reshape(1, 8), hs, {BOYUT, BOYUT}, 0, 0, cv::INTER_NEAREST);
        cv::normalize(hs, hs, 0, 255, cv::NORM_MINMAX);
        hs.convertTo(hs, CV_8U);
        cv::applyColorMap(hs, hs, cv::COLORMAP_VIRIDIS);
        std::vector<cv::Mat> g = {ov::baslikEkle(m, "128x128 resim", 0.5), ov::baslikEkle(hs, "renk H-S 8x8 (satir: H)", 0.5),
                                  ov::baslikEkle(kod, "LBP riu2 kodlari", 0.5), ov::baslikEkle(hogG, "HOG 16x16 hucre", 0.5)};
        cv::imwrite(cikti + "/g1_oznitelikler.png", ov::panel(g, 4, 260, 290));
    }

    r.satir("");
    r.satir("Ciktilar: bolunme.csv, oznitelikler.yml.gz, g1_ornekler.png, g1_oznitelikler.png, g1_rapor.txt");
    r.kaydet(cikti + "/g1_rapor.txt");
    return 0;
}
