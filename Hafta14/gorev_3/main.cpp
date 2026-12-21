// Hafta 14 - Görev 3: cv::ml::SVM ve cv::ml::RTrees eğitimi
//
//   - Aynı öznitelik matrisiyle (renk + LBP + HOG, 1988 boyut) üç model eğitilir:
//       SVM doğrusal çekirdek, SVM RBF çekirdek (parametreler trainAuto ile), RTrees
//   - Modeller modeller/ klasörüne dosya olarak kaydedilir. Test bu programda yapılmaz:
//     Görev 4 modelleri dosyadan yükleyip test kümesinde değerlendirir.
//   - Test kümesine dokunmadan modelleri karşılaştırmak için eğitim kümesi içinde
//     5 katlı çapraz doğrulama doğruluğu da hesaplanır.
//
// Çalıştırma (Hafta14 klasöründen, gorev_1'den sonra):
//   ./gorev_3/gorev_3 [veri_klasoru] [cikti_klasoru] [model_klasoru]

#include "../ortak/siniflandirma_ortak.hpp"

using namespace sn;

int main(int argc, char** argv) {
    const std::string cikti = ov::argVeya(argc, argv, 2, "sonuclar");
    const std::string modelKlasoru = ov::argVeya(argc, argv, 3, "modeller");
    ov::klasorHazirla(modelKlasoru);
    Veri d = veriOku(cikti + "/oznitelikler.yml.gz");
    ov::Rapor r;
    r.satir("Hafta 14 - Gorev 3: cv::ml::SVM ve cv::ml::RTrees egitimi");
    r.satir("============================================================");

    // Sadece eğitim kümesi kullanılır
    const cv::Mat X = matrisYap(d.egitimO, {0, 1, 2}), y = etiketYap(d.egitim);
    r.satir(fmt("Egitim matrisi: %d x %d CV_32F, etiketler %d x 1 CV_32S. Test kumesi bu programda okunmaz.", X.rows,
                X.cols, y.rows));
    r.satir("");

    std::map<std::string, std::vector<int>> bellekTahmini;
    for (const auto& tip : MODEL_TIPLERI) {
        ov::Sure s;
        auto m = modelEgit(tip, X, y);
        double ms = s.ms();
        const std::string yol = modelKlasoru + "/" + tip + ".yml.gz";
        m->save(yol);
        bellekTahmini[tip] = modelTahmin(m, X);
        double egitimDogrulugu = dogruluk(etiketler(d.egitim), bellekTahmini[tip]);

        r.satir("--- " + modelAdi(tip) + " ---");
        if (tip != "rtrees") {
            auto svm = m.dynamicCast<cv::ml::SVM>();
            r.satir(fmt("  trainAuto (10 katli capraz dogrulama, egitim kumesi icinde) ile secilen: C = %g%s", svm->getC(),
                        tip == "svm_rbf" ? fmt(", gamma = %g", svm->getGamma()).c_str() : ""));
            int sv = svm->getUncompressedSupportVectors().rows;
            if (sv == 0) sv = svm->getSupportVectors().rows;
            r.satir(fmt("  destek vektoru sayisi: %d (egitim resimlerinin %%%.0f'i)", sv, 100.0 * sv / X.rows));
            if (tip == "svm_dogrusal")
                r.satir(fmt("  (OpenCV dogrusal cekirdekte her sinif cifti icin destek vektorlerini tek bir agirlik"
                            " vektorune sikistirir: dosyada %d vektor = 5 sinifin 10 cifti)",
                            svm->getSupportVectors().rows));
        } else {
            auto rt = m.dynamicCast<cv::ml::RTrees>();
            r.satir(fmt("  agac: %d, en fazla derinlik: %d, bolmede denenen oznitelik: sqrt(%d) ~ %d", 300,
                        rt->getMaxDepth(), X.cols, static_cast<int>(std::sqrt(X.cols))));
        }
        r.satir(fmt("  egitim suresi: %.1f s, egitim kumesindeki dogruluk: %%%.1f", ms / 1000, 100 * egitimDogrulugu));
        r.satir(fmt("  kaydedildi: %s (%.0f KB)", yol.c_str(), std::filesystem::file_size(yol) / 1024.0));
        r.satir("");
    }

    // Kaydedilen dosyanın gerçekten aynı modeli verdiğinin kontrolü (eğitim verisi üzerinde)
    r.satir("Kayit kontrolu: dosyadan yuklenen model, bellekteki modelle ayni tahminleri veriyor mu?");
    for (const auto& tip : MODEL_TIPLERI) {
        auto yuklenen = modelYukle(tip, modelKlasoru + "/" + tip + ".yml.gz");
        auto t = modelTahmin(yuklenen, X);
        int ayni = 0;
        for (size_t i = 0; i < t.size(); ++i) ayni += t[i] == bellekTahmini[tip][i];
        r.satir(fmt("  %-14s %d / %zu egitim resminde ayni tahmin", modelAdi(tip).c_str(), ayni, t.size()));
    }

    // Eğitim içi çapraz doğrulama: test kümesi kullanılmadan model karşılaştırması
    r.satir("");
    r.satir("Egitim kumesi icinde 5 katli capraz dogrulama (her katta model bastan egitilir, SVM'de");
    r.satir("parametreler de o katin egitim kisminda trainAuto ile secilir; test kumesi kullanilmaz):");
    for (const auto& tip : MODEL_TIPLERI) {
        ov::Sure s;
        double cv = caprazDogrulama(tip, X, y, 5);
        r.satir(fmt("  %-14s %%%.1f  (%.0f s)", modelAdi(tip).c_str(), 100 * cv, s.ms() / 1000));
    }

    r.satir("");
    r.satir("Ciktilar: modeller/svm_dogrusal.yml.gz, modeller/svm_rbf.yml.gz, modeller/rtrees.yml.gz, g3_rapor.txt");
    r.kaydet(cikti + "/g3_rapor.txt");
    return 0;
}
