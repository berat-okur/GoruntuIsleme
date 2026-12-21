// Hafta 14 - Görev 4: Test, doğruluk, karışıklık matrisi ve öznitelik karşılaştırması
//
//   1. Görev 3'te kaydedilen modeller DOSYADAN yüklenir ve test kümesinde çalıştırılır.
//      Görev 2'nin k-NN tahminleriyle birlikte her model için doğruluk ve karışıklık matrisi.
//   2. Test doğruluğu en yüksek model, sadece renk, sadece LBP, sadece HOG ve hepsi birlikte
//      olacak şekilde yeniden eğitilir (yine sadece eğitim kümesiyle), dosyaya kaydedilip
//      dosyadan yüklenerek test edilir. Sonuçlar tablo olarak verilir.
//
// Çalıştırma (Hafta14 klasöründen, gorev_1, gorev_2 ve gorev_3'ten sonra):
//   ./gorev_4/gorev_4 [veri_klasoru] [cikti_klasoru] [model_klasoru]

#include "../ortak/siniflandirma_ortak.hpp"

using namespace sn;

struct Sonuc {
    std::string ad, anahtar;
    std::vector<int> tahmin;
    double dogruluk;
};

int main(int argc, char** argv) {
    const std::string cikti = ov::argVeya(argc, argv, 2, "sonuclar");
    const std::string modelKlasoru = ov::argVeya(argc, argv, 3, "modeller");
    Veri d = veriOku(cikti + "/oznitelikler.yml.gz");
    ov::Rapor r;
    r.satir("Hafta 14 - Gorev 4: test, dogruluk, karisiklik matrisi ve oznitelik karsilastirmasi");
    r.satir("============================================================");

    const cv::Mat Xt = matrisYap(d.testO, {0, 1, 2});
    const std::vector<int> gercek = etiketler(d.test);
    std::vector<Sonuc> sonuclar;

    // ---------------- 1. Kayıtlı modeller (dosyadan) ----------------
    r.satir("Modeller dosyadan yukleniyor:");
    for (const auto& tip : MODEL_TIPLERI) {
        const std::string yol = modelKlasoru + "/" + tip + ".yml.gz";
        ov::Sure s;
        auto m = modelYukle(tip, yol);
        double msY = s.ms();
        ov::Sure s2;
        auto t = modelTahmin(m, Xt);
        double msT = s2.ms();
        r.satir(fmt("  %-28s yukleme %6.0f ms, 147 resim tahmini %6.1f ms", yol.c_str(), msY, msT));
        sonuclar.push_back({modelAdi(tip), tip, t, dogruluk(gercek, t)});
    }
    // Görev 2'nin k-NN tahminleri
    {
        cv::FileStorage fs(cikti + "/g2_tahminler.yml", cv::FileStorage::READ);
        if (!fs.isOpened()) throw std::runtime_error("g2_tahminler.yml yok. Once gorev_2'yi calistirin.");
        for (int k : {1, 3, 5}) {
            std::vector<int> a, b;
            fs[fmt("kendi_D_k%d", k)] >> a;
            fs[fmt("knearest_k%d", k)] >> b;
            sonuclar.push_back({fmt("kendi k-NN (D), k=%d", k), fmt("kendi_D_k%d", k), a, dogruluk(gercek, a)});
            sonuclar.push_back({fmt("cv::ml::KNearest, k=%d", k), fmt("knearest_k%d", k), b, dogruluk(gercek, b)});
        }
    }

    r.satir("");
    r.satir(fmt("Test kumesi (%zu resim) dogruluk orani:", gercek.size()));
    std::vector<size_t> sira(sonuclar.size());
    std::iota(sira.begin(), sira.end(), 0);
    std::stable_sort(sira.begin(), sira.end(), [&](size_t a, size_t b) { return sonuclar[a].dogruluk > sonuclar[b].dogruluk; });
    for (size_t i : sira) {
        int dogru = static_cast<int>(std::lround(sonuclar[i].dogruluk * gercek.size()));
        r.satir(fmt("  %-26s %5.1f%%  (%d / %zu)", sonuclar[i].ad.c_str(), 100 * sonuclar[i].dogruluk, dogru, gercek.size()));
    }

    // Karışıklık matrisleri
    std::vector<cv::Mat> gorseller;
    for (const auto& s : sonuclar) {
        cv::Mat km = karisiklikMatrisi(gercek, s.tahmin);
        r.satir("");
        r.satir(fmt("Karisiklik matrisi - %s (dogruluk %%%.1f):", s.ad.c_str(), 100 * s.dogruluk));
        karisiklikYaz(r, km);
        cv::Mat g = karisiklikCiz(km, fmt("%s - dogruluk %.1f%%", s.ad.c_str(), 100 * s.dogruluk));
        cv::imwrite(cikti + "/g4_karisiklik_" + s.anahtar + ".png", g);
        if (s.anahtar.rfind("svm", 0) == 0 || s.anahtar == "rtrees" || s.anahtar == "kendi_D_k1" ||
            s.anahtar == "knearest_k1")
            gorseller.push_back(g);
    }
    cv::imwrite(cikti + "/g4_karisiklik_panel.png", ov::panel(gorseller, 3, gorseller[0].cols, gorseller[0].rows));

    // ---------------- 2. En iyi model ve öznitelik karşılaştırması ----------------
    // Sadece eğitilebilir modeller (SVM, RTrees) arasından seçilir; k-NN'in eğitimi yoktur.
    size_t enIyi = 0;
    for (size_t i = 1; i < MODEL_TIPLERI.size(); ++i)
        if (sonuclar[i].dogruluk > sonuclar[enIyi].dogruluk) enIyi = i;
    const std::string enIyiTip = sonuclar[enIyi].anahtar;
    r.satir("");
    r.satir("============================================================");
    r.satir(fmt("En iyi model (egitilen modeller arasinda test dogrulugu en yuksek): %s, %%%.1f", sonuclar[enIyi].ad.c_str(),
                100 * sonuclar[enIyi].dogruluk));
    r.satir("Bu model sadece renk, sadece LBP, sadece HOG ve hepsi birlikte yeniden egitiliyor.");
    r.satir("Her secimde: egitim kumesiyle egit (SVM ise trainAuto ile parametreler yeniden secilir),");
    r.satir("dosyaya kaydet, dosyadan yukle, test kumesinde dene.");
    r.satir("");
    struct Secim {
        std::string ad, dosya;
        std::vector<int> parcalar;
    };
    std::vector<Secim> secimler = {{"yalniz renk (H-S, 64)", "renk", {0}},
                                   {"yalniz LBP (160)", "lbp", {1}},
                                   {"yalniz HOG (1764)", "hog", {2}},
                                   {"hepsi birlikte (1988)", "hepsi", {0, 1, 2}}};
    r.satir(fmt("  %-24s %10s %14s %s", "oznitelikler", "test dog.", "egitim suresi", "secilen parametreler"));
    std::ofstream tablo(cikti + "/g4_oznitelik_tablosu.csv");
    tablo << "model,oznitelikler,boyut,test_dogrulugu\n";
    std::vector<int> hepsiTahmin;
    for (const auto& s : secimler) {
        cv::Mat X = matrisYap(d.egitimO, s.parcalar), y = etiketYap(d.egitim);
        cv::Mat T = matrisYap(d.testO, s.parcalar);
        ov::Sure sure;
        auto m = modelEgit(enIyiTip, X, y);
        double ms = sure.ms();
        const std::string yol = modelKlasoru + "/" + enIyiTip + "_" + s.dosya + ".yml.gz";
        m->save(yol);
        auto yuklenen = modelYukle(enIyiTip, yol);
        auto t = modelTahmin(yuklenen, T);
        double a = dogruluk(gercek, t);
        std::string param = "-";
        if (enIyiTip != "rtrees") {
            auto svm = yuklenen.dynamicCast<cv::ml::SVM>();
            param = enIyiTip == "svm_rbf" ? fmt("C = %g, gamma = %g", svm->getC(), svm->getGamma()) : fmt("C = %g", svm->getC());
        }
        r.satir(fmt("  %-24s %9.1f%% %12.1f s  %s", s.ad.c_str(), 100 * a, ms / 1000, param.c_str()));
        tablo << enIyiTip << "," << s.dosya << "," << X.cols << "," << a << "\n";
        if (s.dosya == "hepsi") hepsiTahmin = t;
        cv::Mat km = karisiklikMatrisi(gercek, t);
        cv::imwrite(cikti + "/g4_" + enIyiTip + "_" + s.dosya + "_karisiklik.png",
                    karisiklikCiz(km, fmt("%s, %s - dogruluk %.1f%%", modelAdi(enIyiTip).c_str(), s.ad.c_str(), 100 * a)));
    }

    // Görev 5 için en iyi modelin tahminleri
    {
        cv::FileStorage fs(cikti + "/g4_en_iyi_tahmin.yml", cv::FileStorage::WRITE);
        fs << "model" << enIyiTip << "tahmin" << hepsiTahmin;
    }
    r.satir("");
    r.satir("Ciktilar: g4_rapor.txt, g4_karisiklik_*.png, g4_karisiklik_panel.png, g4_oznitelik_tablosu.csv,");
    r.satir("          modeller/<model>_<oznitelik>.yml.gz, g4_en_iyi_tahmin.yml");
    r.kaydet(cikti + "/g4_rapor.txt");
    return 0;
}
