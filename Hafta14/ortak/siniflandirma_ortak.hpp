#pragma once
// Hafta 14 - Nesne sınıflandırma ortak kodu.
//
// Geçen haftanın (Hafta 13) öznitelik ve yakınlık kodunu doğrudan kullanır:
//   renkHistHS, lbpUniform + lbpIzgaraVektoru, hogHesapla, l2Normalize,
//   birlestir, bhattacharyya, kosinus, oklid
//
// Bu dosyada:
//   1. Veri seçimi ve sınıf oranını koruyan %70 / %30 bölme (sabit tohum)
//   2. Bir resimden renk, LBP ve HOG özniteliklerini çıkarma (128 x 128)
//   3. Öznitelik matrisi (CV_32F) ve etiket vektörü (CV_32S) kurma, dosyaya yazma / okuma
//   4. Geçen haftanın birleşik uzaklığı D ve kendi k-en yakın komşu sınıflandırıcımız
//   5. Doğruluk, karışıklık matrisi ve çizimi

#include "../../Hafta13/ortak/vektor_ortak.hpp"

#include <map>
#include <opencv2/ml.hpp>
#include <set>

namespace sn {

using ov::Vektor;
using ov::fmt;

// ===========================================================================
// 1. Veri seçimi ve bölme
// ===========================================================================
const std::vector<std::string> SINIFLAR = {"airplanes", "Motorbikes", "watch", "bonsai", "butterfly"};
const int SINIF_BASINA_EN_FAZLA = 100;
const double EGITIM_ORANI = 0.70;
const unsigned TOHUM = 42;   // rastgelelik tohumu: her çalıştırmada aynı seçim ve bölme
const int BOYUT = 128;       // her resim (ROI) bu boyuta getirilir

struct Resim {
    std::string yol;    // veri klasörüne göre göreli yol, ör. "airplanes/image_0001.jpg"
    int etiket = 0;     // SINIFLAR içindeki sıra
    bool egitim = false;
};

// Platformdan bağımsız karıştırma: std::shuffle ve std::uniform_int_distribution
// derleyiciye göre farklı sıra üretebilir. mt19937'nin çıktısı standartta
// tanımlıdır, Fisher-Yates'i onunla elle yazınca her makinede aynı sonuç çıkar.
inline void karistir(std::vector<std::string>& v, std::mt19937& rng) {
    for (size_t i = v.size(); i > 1; --i) {
        size_t j = rng() % i;
        std::swap(v[i - 1], v[j]);
    }
}

// Her sınıftan en fazla 100 resim rastgele seçilir, sonra her sınıf kendi içinde
// %70 eğitim / %30 test olarak ayrılır (tabakalı bölme: sınıf oranları korunur).
inline std::vector<Resim> veriSecVeBol(const std::string& veriKlasoru) {
    std::mt19937 rng(TOHUM);
    std::vector<Resim> tum;
    for (int s = 0; s < static_cast<int>(SINIFLAR.size()); ++s) {
        std::vector<std::string> dosyalar;
        for (const auto& e : std::filesystem::directory_iterator(veriKlasoru + "/" + SINIFLAR[s]))
            if (e.path().extension() == ".jpg") dosyalar.push_back(SINIFLAR[s] + "/" + e.path().filename().string());
        if (dosyalar.empty()) throw std::runtime_error("Resim bulunamadi: " + veriKlasoru + "/" + SINIFLAR[s]);
        std::sort(dosyalar.begin(), dosyalar.end());   // klasör okuma sırası işletim sistemine bağlı
        karistir(dosyalar, rng);
        int n = std::min<int>(SINIF_BASINA_EN_FAZLA, static_cast<int>(dosyalar.size()));
        int nEgitim = static_cast<int>(std::lround(n * EGITIM_ORANI));
        for (int i = 0; i < n; ++i) tum.push_back({dosyalar[i], s, i < nEgitim});
    }
    return tum;
}

inline void bolunmeKaydet(const std::string& yol, const std::vector<Resim>& v) {
    std::ofstream f(yol);
    f << "yol,sinif,etiket,kume\n";
    for (const auto& r : v) f << r.yol << "," << SINIFLAR[r.etiket] << "," << r.etiket << "," << (r.egitim ? "egitim" : "test") << "\n";
}

// ===========================================================================
// 2. Öznitelikler
// ===========================================================================
// Geçen haftanın ayarları, 128 x 128'e uyarlanmış hali:
//   renk : HSV H-S histogramı, 8 x 8 = 64 boyut (V kullanılmaz: ışığa daha dayanıklı)
//   LBP  : riu2 (P = 8, R = 1), öncesinde Gauss sigma = 2, 4 x 4 ızgara -> 16 x 10 = 160 boyut
//   HOG  : pencere 128 x 128, hücre 16 x 16, blok 2 x 2 hücre, adım 1 hücre, 9 sele
//          -> 7 x 7 blok x 4 hücre x 9 = 1764 boyut (geçen haftaki 64 x 64 / 8 x 8 ile aynı yapı)
const std::vector<std::string> PARCA_ADLARI = {"renk", "lbp", "hog"};

inline ov::HogAyar hogAyari() {
    ov::HogAyar a;
    a.pencere = {BOYUT, BOYUT};
    a.hucre = 16;
    return a;
}

struct Oznitelik {
    Vektor renk, lbp, hog;
    const Vektor& parca(int i) const { return i == 0 ? renk : (i == 1 ? lbp : hog); }
};

// Her parça kendi içinde L2 normalize edilir (Hafta 13, birlestir ile aynı mantık).
// Böylece 1764 boyutlu HOG, 64 boyutlu renk histogramını sırf uzun olduğu için ezmez.
// Bhattacharyya ve kosinüs ölçeğe bağımsız olduğu için normalizasyon D'yi değiştirmez.
inline Oznitelik oznitelikCikar(const cv::Mat& bgr) {
    cv::Mat r;
    cv::resize(bgr, r, {BOYUT, BOYUT}, 0, 0, cv::INTER_AREA);
    cv::Mat gri = ov::griYap(r), lg;
    cv::GaussianBlur(gri, lg, {0, 0}, 2.0);
    Oznitelik o;
    o.renk = ov::l2Normalize(ov::renkHistHS(r, 8, 8));
    o.lbp = ov::l2Normalize(ov::lbpIzgaraVektoru(ov::lbpUniform(lg, 8, 1.0), 10, 4));
    o.hog = ov::l2Normalize(ov::hogHesapla(gri, hogAyari()).vektor);
    return o;
}

// ===========================================================================
// 3. Öznitelik matrisi ve etiket vektörü
// ===========================================================================
// secim: hangi parçalar (0 renk, 1 lbp, 2 hog). Seçilen parçalar uç uca eklenir ve
// her biri 1/sqrt(K) ile çarpılır (K = seçilen parça sayısı): satırın uzunluğu 1 olur,
// her parçanın Öklid uzaklığına katkısı eşittir (Hafta 13 birlestir, ağırlıklar 1).
inline cv::Mat matrisYap(const std::vector<Oznitelik>& v, const std::vector<int>& secim) {
    int D = 0;
    for (int p : secim) D += static_cast<int>(v[0].parca(p).size());
    cv::Mat X(static_cast<int>(v.size()), D, CV_32F);
    const double k = 1.0 / std::sqrt(static_cast<double>(secim.size()));
    for (int i = 0; i < X.rows; ++i) {
        float* s = X.ptr<float>(i);
        int c = 0;
        for (int p : secim)
            for (double e : v[i].parca(p)) s[c++] = static_cast<float>(e * k);
    }
    return X;
}

inline cv::Mat etiketYap(const std::vector<Resim>& v) {
    cv::Mat y(static_cast<int>(v.size()), 1, CV_32S);
    for (int i = 0; i < y.rows; ++i) y.at<int>(i) = v[i].etiket;
    return y;
}

// Ayrı ayrı parçaları ve dosya listesini saklar; Görev 2-5 buradan okur.
// (Matrisler her görevde matrisYap ile istenen parça seçimine göre kurulur.)
struct Veri {
    std::vector<Resim> egitim, test;
    std::vector<Oznitelik> egitimO, testO;
};

inline cv::Mat parcaMatrisi(const std::vector<Oznitelik>& v, int p) { return matrisYap(v, {p}); }

inline void veriKaydet(const std::string& yol, const Veri& d) {
    cv::FileStorage fs(yol, cv::FileStorage::WRITE);
    auto yaz = [&](const std::string& on, const std::vector<Resim>& r, const std::vector<Oznitelik>& o) {
        std::vector<std::string> yollar;
        for (const auto& x : r) yollar.push_back(x.yol);
        fs << on + "_yollar" << yollar;
        fs << on + "_y" << etiketYap(r);
        for (int p = 0; p < 3; ++p) fs << on + "_" + PARCA_ADLARI[p] << parcaMatrisi(o, p);
    };
    yaz("egitim", d.egitim, d.egitimO);
    yaz("test", d.test, d.testO);
}

inline Veri veriOku(const std::string& yol) {
    cv::FileStorage fs(yol, cv::FileStorage::READ);
    if (!fs.isOpened()) throw std::runtime_error(yol + " okunamadi. Once gorev_1'i calistirin.");
    Veri d;
    auto oku = [&](const std::string& on, std::vector<Resim>& r, std::vector<Oznitelik>& o, bool egitim) {
        std::vector<std::string> yollar;
        fs[on + "_yollar"] >> yollar;
        cv::Mat y;
        fs[on + "_y"] >> y;
        cv::Mat m[3];
        for (int p = 0; p < 3; ++p) fs[on + "_" + PARCA_ADLARI[p]] >> m[p];
        r.resize(yollar.size());
        o.resize(yollar.size());
        for (size_t i = 0; i < yollar.size(); ++i) {
            r[i] = {yollar[i], y.at<int>(static_cast<int>(i)), egitim};
            Vektor* hedef[3] = {&o[i].renk, &o[i].lbp, &o[i].hog};
            for (int p = 0; p < 3; ++p) {
                const float* s = m[p].ptr<float>(static_cast<int>(i));
                hedef[p]->assign(s, s + m[p].cols);
            }
        }
    };
    oku("egitim", d.egitim, d.egitimO, true);
    oku("test", d.test, d.testO, false);
    return d;
}

// ===========================================================================
// 4. Geçen haftanın yakınlık ölçütü ve kendi k-NN sınıflandırıcımız
// ===========================================================================
// Hafta 13 Görev 3'te önerdiğimiz birleşik uzaklık D'nin renk, LBP ve HOG parçaları:
//   renk H-S -> Bhattacharyya, LBP -> Bhattacharyya, HOG -> 1 - kosinüs
//   D = (d_renk + d_lbp + d_hog) / 3, 0 = aynı, 1 = tamamen farklı
// (Hafta 13'teki renk momentleri ve Hu parçaları bu ödevin istediği öznitelikler
// arasında olmadığı için çıkarıldı; kalan parçaların ağırlıkları yine eşit.)
inline double birlesikUzaklik(const Oznitelik& a, const Oznitelik& b) {
    return (ov::bhattacharyya(a.renk, b.renk) + ov::bhattacharyya(a.lbp, b.lbp) + (1.0 - ov::kosinus(a.hog, b.hog))) /
           3.0;
}

// Öklid uzaklığı, matrisYap'ın kurduğu satırlar üzerinde (cv::ml::KNearest ile aynı şey).
inline double satirOklid(const cv::Mat& A, int i, const cv::Mat& B, int j) {
    const float* a = A.ptr<float>(i);
    const float* b = B.ptr<float>(j);
    double s = 0;
    for (int k = 0; k < A.cols; ++k) {
        double d = static_cast<double>(a[k]) - b[k];
        s += d * d;
    }
    return std::sqrt(s);
}

// Bir test örneğinin bütün eğitim örneklerine uzaklıkları verildiğinde k-NN kararı.
// Çoğunluk oyu; oylar eşitse eşit oy alan sınıflardan en yakın komşusu daha yakın olan seçilir.
struct KnnKarar {
    int etiket;
    std::vector<int> komsular;   // en yakından uzağa eğitim indeksleri (k tane)
};

inline KnnKarar knnKarar(const std::vector<double>& uzakliklar, const std::vector<Resim>& egitim, int k) {
    std::vector<int> sira(uzakliklar.size());
    std::iota(sira.begin(), sira.end(), 0);
    std::partial_sort(sira.begin(), sira.begin() + k, sira.end(), [&](int a, int b) {
        return uzakliklar[a] < uzakliklar[b] || (uzakliklar[a] == uzakliklar[b] && a < b);
    });
    std::vector<int> oy(SINIFLAR.size(), 0);
    std::vector<int> ilkSira(SINIFLAR.size(), k);   // sınıfın en yakın komşusunun sırası
    for (int i = 0; i < k; ++i) {
        int e = egitim[sira[i]].etiket;
        oy[e]++;
        ilkSira[e] = std::min(ilkSira[e], i);
    }
    int en = 0;
    for (int s = 1; s < static_cast<int>(oy.size()); ++s)
        if (oy[s] > oy[en] || (oy[s] == oy[en] && ilkSira[s] < ilkSira[en])) en = s;
    return {en, std::vector<int>(sira.begin(), sira.begin() + k)};
}

// Uzaklık matrisi: [test][egitim]
using UzaklikMatrisi = std::vector<std::vector<double>>;

inline UzaklikMatrisi birlesikUzaklikMatrisi(const Veri& d) {
    UzaklikMatrisi U(d.test.size(), std::vector<double>(d.egitim.size()));
    for (size_t i = 0; i < d.test.size(); ++i)
        for (size_t j = 0; j < d.egitim.size(); ++j) U[i][j] = birlesikUzaklik(d.testO[i], d.egitimO[j]);
    return U;
}

inline UzaklikMatrisi oklidUzaklikMatrisi(const cv::Mat& testX, const cv::Mat& egitimX) {
    UzaklikMatrisi U(testX.rows, std::vector<double>(egitimX.rows));
    for (int i = 0; i < testX.rows; ++i)
        for (int j = 0; j < egitimX.rows; ++j) U[i][j] = satirOklid(testX, i, egitimX, j);
    return U;
}

inline std::vector<int> knnTahmin(const UzaklikMatrisi& U, const std::vector<Resim>& egitim, int k) {
    std::vector<int> t;
    for (const auto& satir : U) t.push_back(knnKarar(satir, egitim, k).etiket);
    return t;
}

// ===========================================================================
// 5. Doğruluk ve karışıklık matrisi
// ===========================================================================
// Satır: gerçek sınıf, sütun: tahmin edilen sınıf
inline cv::Mat karisiklikMatrisi(const std::vector<int>& gercek, const std::vector<int>& tahmin) {
    int n = static_cast<int>(SINIFLAR.size());
    cv::Mat m = cv::Mat::zeros(n, n, CV_32S);
    for (size_t i = 0; i < gercek.size(); ++i) m.at<int>(gercek[i], tahmin[i])++;
    return m;
}

inline double dogruluk(const std::vector<int>& gercek, const std::vector<int>& tahmin) {
    int d = 0;
    for (size_t i = 0; i < gercek.size(); ++i) d += gercek[i] == tahmin[i];
    return static_cast<double>(d) / gercek.size();
}

inline std::vector<int> etiketler(const std::vector<Resim>& v) {
    std::vector<int> e;
    for (const auto& r : v) e.push_back(r.etiket);
    return e;
}

// cv::ml modelinin tahminlerini tam sayı etiketlere çevirir
inline std::vector<int> modelTahmin(const cv::Ptr<cv::ml::StatModel>& m, const cv::Mat& X) {
    cv::Mat sonuc;
    m->predict(X, sonuc);
    std::vector<int> t;
    for (int i = 0; i < sonuc.rows; ++i) t.push_back(cvRound(sonuc.at<float>(i)));
    return t;
}

// Karışıklık matrisini metin tablo olarak rapora yazar (sınıf başına duyarlılık ile)
inline void karisiklikYaz(ov::Rapor& r, const cv::Mat& m) {
    std::string bas = fmt("  %-12s", "gercek\\tahmin");
    for (const auto& s : SINIFLAR) bas += fmt(" %10s", s.substr(0, 10).c_str());
    bas += fmt(" %10s", "duyarlilik");
    r.satir(bas);
    for (int i = 0; i < m.rows; ++i) {
        std::string s = fmt("  %-14s", SINIFLAR[i].c_str());
        int top = 0;
        for (int j = 0; j < m.cols; ++j) {
            s += fmt(" %10d", m.at<int>(i, j));
            top += m.at<int>(i, j);
        }
        s += fmt(" %9.0f%%", top ? 100.0 * m.at<int>(i, i) / top : 0.0);
        r.satir(s);
    }
}

// Karışıklık matrisinin görseli: hücre rengi satır içindeki oran, içinde adet
inline cv::Mat karisiklikCiz(const cv::Mat& m, const std::string& baslik) {
    const int n = m.rows, hucre = 74, sol = 120, ust = 64;
    cv::Mat g(ust + n * hucre + 70, sol + n * hucre + 20, CV_8UC3, cv::Scalar(255, 255, 255));
    for (int i = 0; i < n; ++i) {
        int top = 0;
        for (int j = 0; j < n; ++j) top += m.at<int>(i, j);
        for (int j = 0; j < n; ++j) {
            double oran = top ? static_cast<double>(m.at<int>(i, j)) / top : 0.0;
            cv::Mat px(1, 1, CV_8U, cv::Scalar(255 - static_cast<int>(200 * oran))), renk;
            cv::applyColorMap(px, renk, cv::COLORMAP_BONE);
            cv::Rect h(sol + j * hucre, ust + i * hucre, hucre - 2, hucre - 2);
            cv::rectangle(g, h, i == j ? cv::Scalar(renk.at<cv::Vec3b>(0)) : cv::Scalar(renk.at<cv::Vec3b>(0)),
                          cv::FILLED);
            if (i == j) cv::rectangle(g, h, {60, 160, 60}, 2);
            cv::putText(g, std::to_string(m.at<int>(i, j)), {h.x + 26, h.y + 44}, cv::FONT_HERSHEY_SIMPLEX, 0.7,
                        oran > 0.5 ? cv::Scalar(255, 255, 255) : cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
        }
        cv::putText(g, SINIFLAR[i], {6, ust + i * hucre + 42}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1,
                    cv::LINE_AA);
        cv::putText(g, SINIFLAR[i].substr(0, 9), {sol + i * hucre + 4, ust + n * hucre + 22},
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1, cv::LINE_AA);
    }
    cv::putText(g, "satir: gercek sinif, sutun: tahmin", {sol, ust + n * hucre + 52}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                {80, 80, 80}, 1, cv::LINE_AA);
    cv::putText(g, baslik, {10, 30}, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 0}, 1, cv::LINE_AA);
    return g;
}

// Veri klasörünü bulur: argüman verildiyse o, yoksa varsayılan.
inline std::string veriKlasoru(int argc, char** argv) {
    return ov::argVeya(argc, argv, 1, "veri/caltech-101/101_ObjectCategories");
}

// ===========================================================================
// 6. cv::ml modellerinin eğitimi (Görev 3 ve Görev 4'te ortak)
// ===========================================================================
// tip: "svm_dogrusal", "svm_rbf", "rtrees"
//   SVM: C_SVC, parametreler trainAuto ile seçilir. trainAuto sadece kendisine
//        verilen eğitim verisi üzerinde 10 katlı çapraz doğrulama yapar.
//        balanced = true: katlar sınıf oranlarını korur.
//        Doğrusal çekirdekte sadece C, RBF'de C ve gamma aranır (OpenCV varsayılan ızgaraları:
//        C 0.1..500, gamma 1e-5..0.6, logaritmik adımlarla).
//   RTrees: 300 ağaç, derinlik en fazla 25, her bölmede sqrt(boyut) rastgele öznitelik.
//        Rastgelelik tohumu sabitlenir (cv::theRNG), sonuç her çalıştırmada aynı.
inline cv::Ptr<cv::ml::StatModel> modelEgit(const std::string& tip, const cv::Mat& X, const cv::Mat& y) {
    CV_Assert(X.type() == CV_32F && y.type() == CV_32S);
    auto veri = cv::ml::TrainData::create(X, cv::ml::ROW_SAMPLE, y);
    cv::theRNG().state = TOHUM;   // trainAuto'nun kat bölmesi ve RTrees için
    if (tip == "svm_dogrusal" || tip == "svm_rbf") {
        auto svm = cv::ml::SVM::create();
        svm->setType(cv::ml::SVM::C_SVC);
        svm->setKernel(tip == "svm_rbf" ? cv::ml::SVM::RBF : cv::ml::SVM::LINEAR);
        svm->setTermCriteria({cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS, 10000, 1e-6});
        svm->trainAuto(veri, 10, cv::ml::SVM::getDefaultGrid(cv::ml::SVM::C),
                       cv::ml::SVM::getDefaultGrid(cv::ml::SVM::GAMMA),
                       cv::ml::SVM::getDefaultGrid(cv::ml::SVM::P), cv::ml::SVM::getDefaultGrid(cv::ml::SVM::NU),
                       cv::ml::SVM::getDefaultGrid(cv::ml::SVM::COEF), cv::ml::SVM::getDefaultGrid(cv::ml::SVM::DEGREE),
                       true);
        return svm;
    }
    if (tip == "rtrees") {
        auto rt = cv::ml::RTrees::create();
        rt->setMaxDepth(25);
        rt->setMinSampleCount(2);
        rt->setActiveVarCount(0);   // 0 = sqrt(öznitelik sayısı)
        rt->setCalculateVarImportance(false);
        rt->setTermCriteria({cv::TermCriteria::MAX_ITER, 300, 0});
        rt->train(veri);
        return rt;
    }
    throw std::runtime_error("Bilinmeyen model tipi: " + tip);
}

inline cv::Ptr<cv::ml::StatModel> modelYukle(const std::string& tip, const std::string& yol) {
    if (!std::filesystem::exists(yol)) throw std::runtime_error(yol + " bulunamadi. Once gorev_3'u calistirin.");
    if (tip == "rtrees") return cv::Algorithm::load<cv::ml::RTrees>(yol);
    return cv::Algorithm::load<cv::ml::SVM>(yol);
}

const std::vector<std::string> MODEL_TIPLERI = {"svm_dogrusal", "svm_rbf", "rtrees"};

inline std::string modelAdi(const std::string& tip) {
    if (tip == "svm_dogrusal") return "SVM dogrusal";
    if (tip == "svm_rbf") return "SVM RBF";
    return "RTrees";
}

// Sadece eğitim kümesi içinde, sınıf oranlarını koruyan k katlı çapraz doğrulama.
// Her katta model baştan eğitilir (SVM'de trainAuto ile, parametreler de o katın
// eğitim kısmında seçilir). Test kümesine hiç dokunmaz; modelleri test görmeden
// karşılaştırmak için kullanılır.
inline double caprazDogrulama(const std::string& tip, const cv::Mat& X, const cv::Mat& y, int kat = 5) {
    std::vector<int> katNo(X.rows);
    std::vector<int> sayac(SINIFLAR.size(), 0);
    for (int i = 0; i < X.rows; ++i) katNo[i] = sayac[y.at<int>(i)]++ % kat;   // sınıf içinde sırayla dağıt
    int dogru = 0;
    for (int f = 0; f < kat; ++f) {
        cv::Mat Xe, ye, Xd, yd;
        for (int i = 0; i < X.rows; ++i) {
            if (katNo[i] == f) {
                Xd.push_back(X.row(i));
                yd.push_back(y.row(i));
            } else {
                Xe.push_back(X.row(i));
                ye.push_back(y.row(i));
            }
        }
        auto m = modelEgit(tip, Xe, ye);
        auto t = modelTahmin(m, Xd);
        for (int i = 0; i < yd.rows; ++i) dogru += t[i] == yd.at<int>(i);
    }
    return static_cast<double>(dogru) / X.rows;
}

}  // namespace sn
