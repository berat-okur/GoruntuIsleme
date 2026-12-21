// Hafta 14 - Görev 5: Yanlış sınıflandırılan resimler
//
// Görev 4'te seçilen en iyi modelin (bütün özniteliklerle) yanlış sınıflandırdığı
// bütün test resimleri gösterilir. Her hatanın nedenini anlamak için yanına:
//   - tahmin edilen sınıftaki en yakın eğitim resmi (birleşik uzaklık D ile),
//   - gerçek sınıftaki en yakın eğitim resmi
// konur ve iki resme olan renk / LBP / HOG uzaklıkları yazılır. Tahmin edilen sınıfın
// en yakın resmi hangi parçada daha yakınsa, model büyük olasılıkla o parçaya kanmıştır.
// Hataların olası nedenleri README.md'de resim resim yorumlanmıştır.
//
// Çalıştırma (Hafta14 klasöründen, gorev_4'ten sonra):
//   ./gorev_5/gorev_5 [veri_klasoru] [cikti_klasoru]

#include "../ortak/siniflandirma_ortak.hpp"

using namespace sn;

static double parcaUzaklik(const Oznitelik& a, const Oznitelik& b, int p) {
    return p == 2 ? 1.0 - ov::kosinus(a.hog, b.hog) : ov::bhattacharyya(a.parca(p), b.parca(p));
}

int main(int argc, char** argv) {
    const std::string veri = veriKlasoru(argc, argv);
    const std::string cikti = ov::argVeya(argc, argv, 2, "sonuclar");
    Veri d = veriOku(cikti + "/oznitelikler.yml.gz");
    std::string model;
    std::vector<int> tahmin;
    {
        cv::FileStorage fs(cikti + "/g4_en_iyi_tahmin.yml", cv::FileStorage::READ);
        if (!fs.isOpened()) throw std::runtime_error("g4_en_iyi_tahmin.yml yok. Once gorev_4'u calistirin.");
        fs["model"] >> model;
        fs["tahmin"] >> tahmin;
    }
    ov::Rapor r;
    r.satir("Hafta 14 - Gorev 5: yanlis siniflandirilan test resimleri");
    r.satir("============================================================");
    r.satir(fmt("Model: %s, butun oznitelikler (renk + LBP + HOG)", modelAdi(model).c_str()));

    std::vector<int> hatalar;
    for (size_t i = 0; i < d.test.size(); ++i)
        if (tahmin[i] != d.test[i].etiket) hatalar.push_back(static_cast<int>(i));
    r.satir(fmt("Yanlis siniflandirilan: %zu / %zu test resmi", hatalar.size(), d.test.size()));
    r.satir("");
    r.satir("Her hata icin: T = tahmin edilen siniftaki en yakin egitim resmi, G = gercek siniftaki en yakin");
    r.satir("egitim resmi (birlesik uzaklik D ile). Parca uzakliklari: kucuk = daha benzer.");
    r.satir("'T daha yakin' olan parcalar, modeli yanlis sinifa ceken parcalardir.");

    std::ofstream csv(cikti + "/g5_hatalar.csv");
    csv << "no,test_resmi,gercek,tahmin,en_yakin_T,en_yakin_G,renk_T,renk_G,lbp_T,lbp_G,hog_T,hog_G\n";

    auto kare = [&](const std::string& yol, const std::string& yazi, cv::Scalar renk) {
        cv::Mat m = ov::oku(veri + "/" + yol), k;
        double o = 200.0 / std::max(m.cols, m.rows);   // en boy oranı korunur
        cv::resize(m, k, {}, o, o, cv::INTER_AREA);
        cv::Mat c(236, 210, CV_8UC3, cv::Scalar(255, 255, 255));
        k.copyTo(c(cv::Rect((210 - k.cols) / 2, 30 + (200 - k.rows) / 2, k.cols, k.rows)));
        cv::putText(c, yazi, {4, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.45, renk, 1, cv::LINE_AA);
        return c;
    };

    std::vector<cv::Mat> satirlar;
    int no = 0;
    for (int i : hatalar) {
        ++no;
        const auto& t = d.test[i];
        int gEt = t.etiket, tEt = tahmin[i];
        int enT = -1, enG = -1;
        double dT = 1e9, dG = 1e9;
        for (size_t j = 0; j < d.egitim.size(); ++j) {
            double u = birlesikUzaklik(d.testO[i], d.egitimO[j]);
            if (d.egitim[j].etiket == tEt && u < dT) dT = u, enT = static_cast<int>(j);
            if (d.egitim[j].etiket == gEt && u < dG) dG = u, enG = static_cast<int>(j);
        }
        double pT[3], pG[3];
        std::string kanan;
        for (int p = 0; p < 3; ++p) {
            pT[p] = parcaUzaklik(d.testO[i], d.egitimO[enT], p);
            pG[p] = parcaUzaklik(d.testO[i], d.egitimO[enG], p);
            if (pT[p] < pG[p]) kanan += (kanan.empty() ? "" : ", ") + PARCA_ADLARI[p];
        }
        r.satir("");
        r.satir(fmt("%2d) %s : gercek %s, tahmin %s", no, t.yol.c_str(), SINIFLAR[gEt].c_str(), SINIFLAR[tEt].c_str()));
        r.satir(fmt("    T = %-28s D = %.3f   renk %.3f  LBP %.3f  HOG %.3f", d.egitim[enT].yol.c_str(), dT, pT[0], pT[1], pT[2]));
        r.satir(fmt("    G = %-28s D = %.3f   renk %.3f  LBP %.3f  HOG %.3f", d.egitim[enG].yol.c_str(), dG, pG[0], pG[1], pG[2]));
        r.satir("    T daha yakin olan parcalar: " + (kanan.empty() ? std::string("yok") : kanan));
        csv << no << "," << t.yol << "," << SINIFLAR[gEt] << "," << SINIFLAR[tEt] << "," << d.egitim[enT].yol << ","
            << d.egitim[enG].yol << "," << pT[0] << "," << pG[0] << "," << pT[1] << "," << pG[1] << "," << pT[2] << ","
            << pG[2] << "\n";

        cv::Mat s;
        cv::hconcat(std::vector<cv::Mat>{
                        kare(t.yol, fmt("%d) %s -> %s", no, SINIFLAR[gEt].c_str(), SINIFLAR[tEt].c_str()), {0, 0, 200}),
                        kare(d.egitim[enT].yol, fmt("T: en yakin %s", SINIFLAR[tEt].c_str()), {120, 60, 0}),
                        kare(d.egitim[enG].yol, fmt("G: en yakin %s", SINIFLAR[gEt].c_str()), {0, 120, 0})},
                    s);
        cv::copyMakeBorder(s, s, 0, 6, 0, 30, cv::BORDER_CONSTANT, {255, 255, 255});
        satirlar.push_back(s);
    }
    // İki sütunlu panel: her hücre bir hata (test | T | G)
    if (!satirlar.empty())
        cv::imwrite(cikti + "/g5_hatalar.png", ov::panel(satirlar, 2, satirlar[0].cols, satirlar[0].rows));

    // Hangi sınıf çifti en çok karışıyor?
    r.satir("");
    r.satir("Hata sayisi (gercek -> tahmin):");
    std::map<std::pair<int, int>, int> cift;
    for (int i : hatalar) cift[{d.test[i].etiket, tahmin[i]}]++;
    for (const auto& [k, v] : cift) r.satir(fmt("  %-11s -> %-11s %d", SINIFLAR[k.first].c_str(), SINIFLAR[k.second].c_str(), v));

    r.satir("");
    r.satir("Ciktilar: g5_hatalar.png, g5_hatalar.csv, g5_rapor.txt");
    r.kaydet(cikti + "/g5_rapor.txt");
    return 0;
}
