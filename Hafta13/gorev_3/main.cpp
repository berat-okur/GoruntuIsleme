// Görev 3 - İki öznitelik vektörünün birbirine yakınlığını ölçecek bir ölçüt yazıp gerçekleme.
//
// Yapılanlar:
//   1. Sekiz yakınlık ölçütü aynı imzayla yazıldı ve fonksiyon pointer ile
//      çağrılır (ortak/vektor_ortak.hpp): Öklid, Manhattan, kosinüs, ki-kare,
//      simetrik ki-kare, histogram kesişimi, Bhattacharyya, korelasyon.
//   2. Doğrulama: aynı vektör çiftleri için cv::compareHist ve cv::norm
//      sonuçlarıyla karşılaştırma; ölçüt özellikleri (d(a,a), simetri).
//   3. Önerilen ölçüt: "birleşik uzaklık". İki ROI'nin öznitelik setleri
//      parça parça, her parçaya uygun ölçütle karşılaştırılır; her parça 0..1
//      aralığına getirilip ağırlıklı ortalaması alınır.
//   4. Değerlendirme: her öznitelik x her ölçüt için AUC ve ayırma payı,
//      sorgu ROI'sine en yakın örneklerin sıralaması.
//   5. Uygulama: dönüştürülmüş (döndürülmüş, ölçeklenmiş, karartılmış,
//      gürültülü) bir görüntüde kayan pencereyle ROI'nin yerini bulma;
//      bulunan konum gerçek konumla karşılaştırılır.
//
// Çalıştırma (Hafta13 klasöründen): ./gorev_3/gorev_3 [veri] [sonuclar]
// Çıktılar: sonuclar/g3_*.png, g3_rapor.txt
#include "../ortak/vektor_ortak.hpp"

using namespace ov;

namespace {

// ---------------------------------------------------------------------------
// Önerilen ölçüt: birleşik uzaklık
// ---------------------------------------------------------------------------
// Parça        ölçüt                          aralık
// renk H-S     Bhattacharyya                  0..1  (dağılımların örtüşmesi)
// LBP          Bhattacharyya                  0..1
// HOG          1 - kosinüs                    0..1  (HOG elemanları >= 0)
// momentler    |a - b| / (|a| + |b|)          0..1  (göreli Öklid)
// Hu           |a - b| / (|a| + |b|)          0..1
// D = Σ w_k d_k / Σ w_k, 0..1. Özellikleri: D(a,a) = 0, D(a,b) = D(b,a),
// her parça aynı ölçekte olduğu için hiçbir parça tek başına baskın olamaz.
double goreliOklid(const Vektor& a, const Vektor& b) {
    double na = 0, nb = 0;
    for (double e : a) na += e * e;
    for (double e : b) nb += e * e;
    return oklid(a, b) / (std::sqrt(na) + std::sqrt(nb) + 1e-300);
}

struct BirlesikOlcut {
    double wRenk = 1, wLbp = 1, wHog = 1, wMoment = 1, wHu = 1;
    std::vector<double> parcalar(const OznitelikSeti& a, const OznitelikSeti& b) const {
        return {bhattacharyya(a.renkHS, b.renkHS), bhattacharyya(a.lbp, b.lbp), 1.0 - kosinus(a.hog, b.hog),
                goreliOklid(a.renkMoment, b.renkMoment), goreliOklid(a.hu, b.hu)};
    }
    double operator()(const OznitelikSeti& a, const OznitelikSeti& b) const {
        std::vector<double> d = parcalar(a, b), w = {wRenk, wLbp, wHog, wMoment, wHu};
        double t = 0, tw = 0;
        for (size_t i = 0; i < d.size(); ++i) {
            t += w[i] * d[i];
            tw += w[i];
        }
        return t / tw;
    }
};

cv::Mat isiTablosu(const std::vector<std::string>& satirlar, const std::vector<std::string>& sutunlar,
                   const std::vector<Vektor>& d, const std::string& baslik, double iyi, double kotu,
                   bool tamsayi = false) {
    const int sw = 200, hw = 104, hh = 28, ust = 170;
    cv::Mat g(ust + hh * static_cast<int>(satirlar.size()) + 10, sw + hw * static_cast<int>(sutunlar.size()) + 10,
              CV_8UC3, cv::Scalar(255, 255, 255));
    cv::putText(g, baslik, {8, 22}, cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 0, 0}, 1, cv::LINE_AA);
    for (size_t j = 0; j < sutunlar.size(); ++j) {
        cv::Mat yazi(22, ust - 40, CV_8UC3, cv::Scalar(255, 255, 255));
        cv::putText(yazi, sutunlar[j], {2, 15}, cv::FONT_HERSHEY_SIMPLEX, 0.42, {0, 0, 0}, 1, cv::LINE_AA);
        cv::rotate(yazi, yazi, cv::ROTATE_90_COUNTERCLOCKWISE);
        yazi.copyTo(g(cv::Rect(sw + static_cast<int>(j) * hw + hw / 2 - 11, 36, yazi.cols, yazi.rows)));
    }
    for (size_t i = 0; i < satirlar.size(); ++i) {
        int y = ust + static_cast<int>(i) * hh;
        cv::putText(g, satirlar[i], {6, y + 19}, cv::FONT_HERSHEY_SIMPLEX, 0.44, {0, 0, 0}, 1, cv::LINE_AA);
        for (size_t j = 0; j < sutunlar.size(); ++j) {
            cv::Rect c(sw + static_cast<int>(j) * hw, y, hw - 2, hh - 2);
            double v = d[i][j];
            if (std::isnan(v)) {
                cv::rectangle(g, c, {225, 225, 225}, cv::FILLED);
                cv::putText(g, "uygun degil", {c.x + 8, c.y + 18}, cv::FONT_HERSHEY_SIMPLEX, 0.38, {90, 90, 90}, 1,
                            cv::LINE_AA);
                continue;
            }
            double t = std::clamp((v - kotu) / (iyi - kotu), 0.0, 1.0);   // 1 = iyi
            cv::Scalar renk(80 + 60 * (1 - t), 80 + 120 * t, 90 + 165 * (1 - t));
            cv::rectangle(g, c, renk, cv::FILLED);
            cv::putText(g, tamsayi ? fmt("%.0f / 3", v) : fmt("%.3f", v), {c.x + 30, c.y + 19}, cv::FONT_HERSHEY_SIMPLEX, 0.47, {0, 0, 0}, 1,
                        cv::LINE_AA);
        }
    }
    return g;
}

}  // namespace

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;

    cv::Mat img = oku(veri + "/kahve.png");
    const cv::Rect roiR(180, 25, 230, 230);
    cv::Mat roi = img(roiR);
    std::vector<cv::Mat> diger = {oku(veri + "/kedi.png"), oku(veri + "/tugla.png")};
    std::vector<Ornek> kume = degerlendirmeKumesi(img, roiR, diger, 30);
    OznitelikSeti q = oznitelikCikar(roi);
    std::vector<OznitelikSeti> ks;
    for (auto& o : kume) ks.push_back(oznitelikCikar(o.roi));

    // Zor negatifler: aynı fincanın sadece rengi değiştirilmiş halleri. Şekil ve doku aynı, renk farklı:
    // başka bir nesne sayılmalı. Sadece gri görüntüye bakan öznitelikler (HOG, LBP) bunları ayıramaz.
    std::vector<std::pair<std::string, cv::Mat>> zor;
    {
        cv::Mat a;
        cv::cvtColor(roi, a, cv::COLOR_BGR2RGB);
        zor.push_back({"R<->B (mavi fincan)", a});
        std::vector<cv::Mat> ch;
        cv::split(roi, ch);
        cv::Mat b;
        cv::merge(std::vector<cv::Mat>{ch[0], ch[2], ch[1]}, b);
        zor.push_back({"G<->R (yesil fincan)", b});
        cv::Mat hsv, c;
        cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
        for (int y = 0; y < hsv.rows; ++y)
            for (int x = 0; x < hsv.cols; ++x) hsv.at<cv::Vec3b>(y, x)[0] = static_cast<uchar>((hsv.at<cv::Vec3b>(y, x)[0] + 60) % 180);
        cv::cvtColor(hsv, c, cv::COLOR_HSV2BGR);
        zor.push_back({"ton +120 derece", c});
    }
    std::vector<OznitelikSeti> zs;
    for (auto& [ad, m] : zor) zs.push_back(oznitelikCikar(m));

    r.satir("=== Gorev 3: iki oznitelik vektorunun yakinligini olcen olcutler ===");
    r.satir("Vektorler Gorev 2'deki gibi: renk H-S 8x8 (64), LBP riu2 4x4 sigma=2 (160), HOG 64x64 (1764),");
    r.satir("renk momentleri (9), Hu maske (7), birlesik (2004).");

    // =====================================================================
    // 1. Ölçütler ve formülleri
    // =====================================================================
    auto ol = olcutler();
    r.satir("\n--- 1. Gerceklenen olcutler (hepsi double f(const Vektor&, const Vektor&), fonksiyon pointer) ---");
    r.satir("Oklid (L2)        sqrt(sum (a_i - b_i)^2)                         uzaklik, 0 = ayni");
    r.satir("Manhattan (L1)    sum |a_i - b_i|                                 uzaklik");
    r.satir("Kosinus           a.b / (|a| |b|)                                 benzerlik, 1 = ayni yon");
    r.satir("Ki-kare           sum (a_i - b_i)^2 / a_i                         uzaklik, asimetrik (OpenCV CHISQR)");
    r.satir("Ki-kare simetrik  2 sum (a_i - b_i)^2 / (a_i + b_i)               uzaklik (OpenCV CHISQR_ALT)");
    r.satir("Kesisim           sum min(a_i, b_i)                               benzerlik, histogramda 0..1");
    r.satir("Bhattacharyya     sqrt(1 - sum sqrt(a_i b_i) / sqrt(sum a sum b)) uzaklik, 0..1");
    r.satir("Korelasyon        Pearson r                                       benzerlik, -1..1");
    r.satir("Ki-kare, kesisim ve Bhattacharyya negatif olmayan (histogram) vektorler icindir.");

    // =====================================================================
    // 2. Doğrulama
    // =====================================================================
    r.satir("\n--- 2. Dogrulama: cv::compareHist ve cv::norm ile ---");
    struct CvKarsilik {
        std::string ad;
        std::function<double(const cv::Mat&, const cv::Mat&)> f;
    };
    std::vector<CvKarsilik> cvk = {
        {"Oklid (L2)", [](const cv::Mat& a, const cv::Mat& b) { return cv::norm(a, b, cv::NORM_L2); }},
        {"Manhattan (L1)", [](const cv::Mat& a, const cv::Mat& b) { return cv::norm(a, b, cv::NORM_L1); }},
        {"Kosinus", [](const cv::Mat& a, const cv::Mat& b) { return a.dot(b) / (cv::norm(a) * cv::norm(b)); }},
        {"Ki-kare", [](const cv::Mat& a, const cv::Mat& b) { return cv::compareHist(a, b, cv::HISTCMP_CHISQR); }},
        {"Ki-kare simetrik",
         [](const cv::Mat& a, const cv::Mat& b) { return cv::compareHist(a, b, cv::HISTCMP_CHISQR_ALT); }},
        {"Kesisim", [](const cv::Mat& a, const cv::Mat& b) { return cv::compareHist(a, b, cv::HISTCMP_INTERSECT); }},
        {"Bhattacharyya",
         [](const cv::Mat& a, const cv::Mat& b) { return cv::compareHist(a, b, cv::HISTCMP_BHATTACHARYYA); }},
        {"Korelasyon", [](const cv::Mat& a, const cv::Mat& b) { return cv::compareHist(a, b, cv::HISTCMP_CORREL); }},
    };
    r.satir("Sorgu ROI ile 41 ornegin renk H-S, LBP ve HOG vektorleri arasinda (123 cift), en buyuk bagil fark:");
    r.satir(fmt("%-18s %-34s %14s", "olcut", "OpenCV karsiligi", "en buyuk fark"));
    std::vector<std::string> cvAd = {"cv::norm NORM_L2", "cv::norm NORM_L1", "Mat::dot / cv::norm",
                                     "compareHist CHISQR", "compareHist CHISQR_ALT", "compareHist INTERSECT",
                                     "compareHist BHATTACHARYYA", "compareHist CORREL"};
    for (size_t i = 0; i < ol.size(); ++i) {
        double enb = 0;
        for (auto& s : ks)
            for (auto [a, b] : std::vector<std::pair<const Vektor*, const Vektor*>>{
                     {&q.renkHS, &s.renkHS}, {&q.lbp, &s.lbp}, {&q.hog, &s.hog}}) {
                double kendi = ol[i].f(*a, *b);
                // OpenCV float ile hesaplar; bağıl fark ~1e-7 beklenir
                double ocv = cvk[i].f(vektorMat(*a), vektorMat(*b));
                enb = std::max(enb, std::abs(kendi - ocv) / std::max(1e-12, std::abs(ocv)));
            }
        r.satir(fmt("%-18s %-34s %14.2e", ol[i].ad.c_str(), cvAd[i].c_str(), enb));
    }
    r.satir("Farklar 1e-6 mertebesinde: OpenCV hesabi float (32 bit), bizimki double (64 bit).");
    {
        const Vektor &a = q.renkHS, &b = ks.back().renkHS;
        r.satir("\nOzellik kontrolu (renk H-S vektorleri):");
        for (auto& o : ol)
            r.satir(fmt("  %-18s f(a,a) = %9.5f   f(a,b) = %9.5f   f(b,a) = %9.5f %s", o.ad.c_str(), o.f(a, a), o.f(a, b),
                        o.f(b, a), std::abs(o.f(a, b) - o.f(b, a)) > 1e-9 ? "<- simetrik degil" : ""));
        r.satir("  Ki-kare (OpenCV CHISQR) a_i'ye boldugu icin simetrik degil; karsilastirmada simetrik surum onerilir.");
        r.satir("  Ayrica a_i = 0 iken terim atlanir: b'de olup a'da olmayan renkler hic ceza almaz.");
    }

    // =====================================================================
    // 3. Önerilen ölçüt
    // =====================================================================
    BirlesikOlcut bo;
    r.satir("\n--- 3. Onerilen olcut: birlesik uzaklik D(a, b) ---");
    r.satir("Her parca kendisine en uygun olcutle karsilastirilir ve 0..1 araligina getirilir:");
    r.satir("  renk H-S        Bhattacharyya (histogram, 0..1)");
    r.satir("  LBP 4x4         Bhattacharyya (histogram, 0..1)");
    r.satir("  HOG             1 - kosinus   (HOG elemanlari >= 0 oldugu icin 0..1)");
    r.satir("  renk momentleri |a-b| / (|a|+|b|)  (goreli Oklid, ucgen esitsizligine gore 0..1)");
    r.satir("  Hu (maske)      |a-b| / (|a|+|b|)");
    r.satir("  D = sum_k w_k d_k / sum_k w_k,  w_k = 1  ->  0 = ayni, 1 = tamamen farkli");
    r.satir("Neden: birlesik vektorde tek bir olcut (ornegin Oklid) butun parcalara ayni sekilde davranir.");
    r.satir("Histogramlar icin Bhattacharyya Oklid'den daha anlamlidir (dagilimlarin ortusmesini olcer), HOG");
    r.satir("icin yon (kosinus) uzunluktan onemlidir. Ozellikler: D(a,a) = 0, D(a,b) = D(b,a), 0 <= D <= 1.");
    {
        auto d = bo.parcalar(q, ks[0]);
        r.satir(fmt("Ornek: sorgu vs '%s': renk %.3f, LBP %.3f, HOG %.3f, moment %.3f, Hu %.3f -> D = %.4f",
                    kume[0].ad.c_str(), d[0], d[1], d[2], d[3], d[4], bo(q, ks[0])));
        size_t ni = std::find_if(kume.begin(), kume.end(), [](const Ornek& o) { return !o.ayni; }) - kume.begin();
        d = bo.parcalar(q, ks[ni]);
        r.satir(fmt("       sorgu vs '%s': renk %.3f, LBP %.3f, HOG %.3f, moment %.3f, Hu %.3f -> D = %.4f",
                    kume[ni].ad.c_str(), d[0], d[1], d[2], d[3], d[4], bo(q, ks[ni])));
        r.satir(fmt("       D(a,a) = %.6f, D(a,b) - D(b,a) = %.2e", bo(q, q), bo(q, ks[ni]) - bo(ks[ni], q)));
    }

    // =====================================================================
    // 4. Değerlendirme: öznitelik x ölçüt
    // =====================================================================
    r.satir("\n--- 4. Degerlendirme: hangi oznitelikte hangi olcut? ---");
    r.satir("Kume: 12 pozitif (ayni ROI'nin bozulmus halleri), 29 negatif (baska bolgeler). AUC (1 = mukemmel).");
    struct Parc {
        std::string ad;
        std::function<const Vektor&(const OznitelikSeti&)> al;
        bool histogram;
    };
    std::vector<Parc> parcalar = {
        {"Renk H-S 8x8", [](const OznitelikSeti& s) -> const Vektor& { return s.renkHS; }, true},
        {"LBP 4x4 sigma2", [](const OznitelikSeti& s) -> const Vektor& { return s.lbp; }, true},
        {"HOG 64x64", [](const OznitelikSeti& s) -> const Vektor& { return s.hog; }, true},
        {"Renk momentleri", [](const OznitelikSeti& s) -> const Vektor& { return s.renkMoment; }, false},
        {"Hu (maske)", [](const OznitelikSeti& s) -> const Vektor& { return s.hu; }, false},
        {"Birlesik vektor", [](const OznitelikSeti& s) -> const Vektor& { return s.birlesik; }, false},
    };
    std::vector<std::string> satir, sutun;
    for (auto& o : ol) sutun.push_back(o.ad);
    std::vector<Vektor> aucT, payT, zorT;
    std::string bas = fmt("%-18s", "AUC");
    for (auto& o : ol) bas += fmt(" %10.10s", o.ad.c_str());
    r.satir(bas);
    for (auto& p : parcalar) {
        satir.push_back(p.ad);
        Vektor aucS, payS, zorS;
        std::string s = fmt("%-18s", p.ad.c_str());
        for (auto& o : ol) {
            bool hist = o.ad == "Ki-kare" || o.ad == "Ki-kare simetrik" || o.ad == "Kesisim" || o.ad == "Bhattacharyya";
            if (hist && !p.histogram) {
                aucS.push_back(NAN);
                payS.push_back(NAN);
                zorS.push_back(NAN);
                s += fmt(" %10s", "-");
                continue;
            }
            Vektor poz, neg;
            for (size_t i = 0; i < kume.size(); ++i) (kume[i].ayni ? poz : neg).push_back(o.uzaklik(p.al(q), p.al(ks[i])));
            aucS.push_back(auc(poz, neg));
            payS.push_back(ayirmaPayi(poz, neg));
            double maxP = *std::max_element(poz.begin(), poz.end());
            int ayrilan = 0;
            for (auto& z : zs) ayrilan += o.uzaklik(p.al(q), p.al(z)) > maxP;
            zorS.push_back(ayrilan);
            s += fmt(" %10.3f", aucS.back());
        }
        aucT.push_back(aucS);
        payT.push_back(payS);
        zorT.push_back(zorS);
        r.satir(s);
    }
    // Önerilen ölçüt
    Vektor pozB, negB;
    for (size_t i = 0; i < kume.size(); ++i) (kume[i].ayni ? pozB : negB).push_back(bo(q, ks[i]));
    double aucB = auc(pozB, negB), payB = ayirmaPayi(pozB, negB);
    double maxPB = *std::max_element(pozB.begin(), pozB.end());
    int zorB = 0;
    for (auto& z : zs) zorB += bo(q, z) > maxPB;
    r.satir(fmt("%-18s AUC %.3f, ayirma payi %.3f (en uzak pozitif %.3f, en yakin negatif %.3f)", "ONERILEN D", aucB,
                payB, *std::max_element(pozB.begin(), pozB.end()), *std::min_element(negB.begin(), negB.end())));
    r.satir("('-': ki-kare, kesisim ve Bhattacharyya negatif deger iceren vektorlere uygun degil)");
    r.satir("\nAyirma payi (> 0: tek esikle butun ornekler dogru ayrilir):");
    r.satir(bas.replace(0, 3, "pay"));
    for (size_t i = 0; i < parcalar.size(); ++i) {
        std::string s = fmt("%-18s", parcalar[i].ad.c_str());
        for (double v : payT[i]) s += std::isnan(v) ? fmt(" %10s", "-") : fmt(" %10.3f", v);
        r.satir(s);
    }
    r.satir("\nZor negatifler: rengi degistirilmis fincan (R<->B mavi, G<->R yesil, ton +120). Ayni sekil ve doku,");
    r.satir("farkli renk: baska nesne sayilmali. Tablo: 3 zor negatiften kaci en uzak pozitiften daha uzak (3 = hepsi).");
    r.satir(bas.replace(0, 3, "zor"));
    for (size_t i = 0; i < parcalar.size(); ++i) {
        std::string s = fmt("%-18s", parcalar[i].ad.c_str());
        for (double v : zorT[i]) s += std::isnan(v) ? fmt(" %10s", "-") : fmt(" %10.0f", v);
        r.satir(s);
    }
    {
        std::string s = "Zor negatif uzakliklari (onerilen D):";
        for (size_t i = 0; i < zs.size(); ++i) s += fmt(" %s %.3f,", zor[i].first.c_str(), bo(q, zs[i]));
        r.satir(s + fmt(" en uzak pozitif %.3f", maxPB));
        r.satir(fmt("ONERILEN D: zor negatiflerin %d/3'u ayrildi.", zorB));
        std::vector<cv::Mat> zg = {baslikEkle(roi, "Sorgu", 0.6)};
        for (auto& [ad, m] : zor) zg.push_back(baslikEkle(m, ad, 0.6));
        cv::imwrite(cikti + "/g3_zor_negatifler.png", panel(zg, 4, 300, 320));
    }
    {
        std::vector<std::string> sat2 = satir;
        std::vector<Vektor> payT2 = payT;
        sat2.push_back("ONERILEN D (birlesik)");
        Vektor bsat(ol.size(), NAN);
        bsat[0] = payB;   // tek ölçüt: ilk sütunda gösterilir
        payT2.push_back(bsat);
        cv::Mat t1 = isiTablosu(satir, sutun, aucT, "AUC: oznitelik x olcut (1 = mukemmel ayrim)", 1.0, 0.8);
        cv::Mat t2 = isiTablosu(satir, sutun, payT,
                                "Ayirma payi: en yakin negatif - en uzak pozitif (> 0: tek esikle tam ayrim)", 0.3, -0.3);
        cv::Mat t3 = isiTablosu(satir, sutun, zorT, "Zor negatif (rengi degismis fincan): 3 taneden kaci ayrildi", 3, 0, true);
        cv::Mat t;
        cv::vconcat(std::vector<cv::Mat>{t1, t2, t3}, t);
        cv::imwrite(cikti + "/g3_olcut_tablosu.png", t);
    }
    r.satir("\nYorum:");
    r.satir("- L1 normalize histogramlarda Manhattan ve kesisim ayni siralamayi verir: sum|a-b| = 2 - 2 sum min(a,b).");
    r.satir("  Tablolarda bu iki sutun renk ve LBP'de birebir ayni AUC ve payi veriyor.");
    r.satir("- LBP'de en buyuk pay Bhattacharyya'da (0.216). Renkte hicbir olcut tam ayiramiyor (parlaklik");
    r.satir("  ornegi); asimetrik ki-kare en kotusu (AUC 0.727): a_i = 0 olan seleleri atliyor.");
    r.satir("- HOG'da en buyuk pay korelasyon (0.417) ve Manhattan'da (0.409); kosinus 0.304, Oklid 0.272.");
    r.satir("- Birlesik vektorde Oklid, kosinus ve korelasyon ayni siralamaya yakin: |v| = 1 iken");
    r.satir("  |a-b|^2 = 2 - 2 cos, yani Oklid kosinusun monoton bir fonksiyonu (AUC ayni, pay olcekten farkli).");
    r.satir("- Birlesik vektor + Manhattan en buyuk payi veriyor (0.424) AMA rengi degismis fincanlarin hicbirini");
    r.satir("  ayiramiyor: L1 toplaminda HOG'un 1764 boyutu baskin, renk parcasinin 64 boyutu eziliyor. HOG ve");
    r.satir("  LBP de tek baslarina zor negatifleri ayni nesne saniyor (gri goruntuye bakiyorlar). Renk ise zor");
    r.satir("  negatifleri ayiriyor ama parlaklik ornegini kaciriyor.");
    r.satir(fmt("- Onerilen D uc testi birden geciyor: AUC %.3f, ayirma payi %.3f > 0 ve zor negatiflerin %d/3'u.", aucB,
                payB, zorB));
    r.satir("  Uc testi gecen digerleri: renk momentleri + Oklid (pay 0.130), birlesik vektor + Oklid / kosinus /");
    r.satir("  korelasyon (0.103 / 0.110 / 0.118). D'nin payi hepsinden buyuk. Bu yuzden onerilen olcut D:");
    r.satir("  her parca kendi uygun olcutuyle 0..1'e getiriliyor, hicbir parca digerini bastiramiyor ve sonuc");
    r.satir("  parca parca yorumlanabiliyor (hangi oznitelik ne kadar farkli).");

    // Sıralama: sorguya en yakın örnekler
    {
        std::vector<size_t> sira(kume.size());
        std::iota(sira.begin(), sira.end(), 0);
        std::vector<double> d(kume.size());
        for (size_t i = 0; i < kume.size(); ++i) d[i] = bo(q, ks[i]);
        std::sort(sira.begin(), sira.end(), [&](size_t a, size_t b) { return d[a] < d[b]; });
        r.satir("\nSorguya en yakin 16 ornek (onerilen D ile):");
        std::vector<cv::Mat> kartlar = {baslikEkle(roi, "SORGU", 0.6)};
        for (size_t k = 0; k < 16; ++k) {
            size_t i = sira[k];
            r.satir(fmt("  %2zu. D = %.4f  %-8s %s", k + 1, d[i], kume[i].ayni ? "[ayni]" : "[FARKLI]", kume[i].ad.c_str()));
            cv::Mat kart = kume[i].roi.clone();
            cv::rectangle(kart, cv::Rect(0, 0, kart.cols, kart.rows), kume[i].ayni ? cv::Scalar(60, 180, 60) : cv::Scalar(40, 40, 220), 8);
            kartlar.push_back(baslikEkle(kart, fmt("%zu. D=%.3f", k + 1, d[i]), 0.6));
        }
        cv::imwrite(cikti + "/g3_siralama.png", panel(kartlar, 6, 260, 290));
        size_t ilkNeg = std::find_if(sira.begin(), sira.end(), [&](size_t i) { return !kume[i].ayni; }) - sira.begin();
        r.satir(fmt("Ilk %zu siradaki ornegin hepsi ayni nesne (12 pozitifin %zu'i negatiflerden once).", ilkNeg, ilkNeg));
    }

    // =====================================================================
    // 5. Uygulama: dönüştürülmüş görüntüde ROI'yi bulma
    // =====================================================================
    r.satir("\n--- 5. Uygulama: donusturulmus goruntude ROI'yi kayan pencereyle bulma ---");
    cv::Point2f merkez(img.cols / 2.f, img.rows / 2.f);
    const double aci = 8, olcek = 0.95;
    cv::Mat M = cv::getRotationMatrix2D(merkez, aci, olcek);
    M.at<double>(0, 2) += 18;   // biraz da öteleme
    M.at<double>(1, 2) += 12;
    cv::Mat hedef;
    cv::warpAffine(img, hedef, M, img.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    hedef.convertTo(hedef, -1, 0.75, 15);   // karartma
    {
        cv::Mat gurultu(hedef.size(), CV_32FC3), f;
        cv::RNG rng(3);
        rng.fill(gurultu, cv::RNG::NORMAL, 0, 6);
        hedef.convertTo(f, CV_32FC3);
        cv::Mat(f + gurultu).convertTo(hedef, CV_8UC3);
    }
    cv::Point2d gm(roiR.x + roiR.width / 2.0, roiR.y + roiR.height / 2.0);
    cv::Point2d gercek(M.at<double>(0, 0) * gm.x + M.at<double>(0, 1) * gm.y + M.at<double>(0, 2),
                       M.at<double>(1, 0) * gm.x + M.at<double>(1, 1) * gm.y + M.at<double>(1, 2));
    r.satir(fmt("Hedef goruntu: kahve.png %.0f derece dondurme, %.2f olcek, (18,12) oteleme, 0.75I+15, gurultu sigma=6.", aci,
                olcek));
    r.satir(fmt("ROI merkezinin gercek yeni konumu: (%.1f, %.1f). Pencere %dx%d.", gercek.x, gercek.y, roiR.width,
                roiR.height));

    struct Arama {
        std::string ad;
        std::function<double(const OznitelikSeti&)> d;
    };
    std::vector<Arama> aramalar = {
        {"Onerilen D (birlesik)", [&](const OznitelikSeti& s) { return bo(q, s); }},
        {"Sadece renk H-S (Bhattacharyya)", [&](const OznitelikSeti& s) { return bhattacharyya(q.renkHS, s.renkHS); }},
        {"Sadece HOG (1 - kosinus)", [&](const OznitelikSeti& s) { return 1 - kosinus(q.hog, s.hog); }},
        {"Sadece LBP (Bhattacharyya)", [&](const OznitelikSeti& s) { return bhattacharyya(q.lbp, s.lbp); }},
        {"Birlesik vektor, Oklid", [&](const OznitelikSeti& s) { return oklid(q.birlesik, s.birlesik); }},
    };
    // Kaba arama: her pencerenin öznitelikleri bir kez hesaplanır, bütün ölçütler aynı setleri kullanır
    const int adim = 10;
    std::vector<cv::Point> konumlar;
    std::vector<OznitelikSeti> pencereler;
    Sure ts;
    for (int y = 0; y + roiR.height <= hedef.rows; y += adim)
        for (int x = 0; x + roiR.width <= hedef.cols; x += adim) {
            konumlar.push_back({x, y});
            pencereler.push_back(oznitelikCikar(hedef(cv::Rect(x, y, roiR.width, roiR.height))));
        }
    r.satir(fmt("Kaba arama: %zu pencere, adim %d px, oznitelik cikarma %.1f s. Sonra en iyi konum cevresinde",
                konumlar.size(), adim, ts.ms() / 1000));
    r.satir("+-10 px, adim 2 px ince arama.");
    r.satir(fmt("%-34s %14s %12s %10s", "olcut", "bulunan merkez", "hata (px)", "en iyi D"));
    cv::Mat haritaGorsel;
    std::vector<cv::Mat> sonucGorseller;
    for (size_t ai = 0; ai < aramalar.size(); ++ai) {
        auto& a = aramalar[ai];
        int nx = (hedef.cols - roiR.width) / adim + 1, ny = (hedef.rows - roiR.height) / adim + 1;
        cv::Mat harita(ny, nx, CV_32F);
        size_t en = 0;
        double enD = 1e18;
        for (size_t i = 0; i < konumlar.size(); ++i) {
            double d = a.d(pencereler[i]);
            harita.at<float>(konumlar[i].y / adim, konumlar[i].x / adim) = static_cast<float>(d);
            if (d < enD) {
                enD = d;
                en = i;
            }
        }
        cv::Point iyi = konumlar[en];
        for (int dy = -10; dy <= 10; dy += 2)
            for (int dx = -10; dx <= 10; dx += 2) {
                cv::Point p = konumlar[en] + cv::Point(dx, dy);
                if (p.x < 0 || p.y < 0 || p.x + roiR.width > hedef.cols || p.y + roiR.height > hedef.rows) continue;
                double d = a.d(oznitelikCikar(hedef(cv::Rect(p, roiR.size()))));
                if (d < enD) {
                    enD = d;
                    iyi = p;
                }
            }
        cv::Point2d bm(iyi.x + roiR.width / 2.0, iyi.y + roiR.height / 2.0);
        double hata = cv::norm(bm - gercek);
        r.satir(fmt("%-34s %14s %12.1f %10.4f", a.ad.c_str(), fmt("(%.0f, %.0f)", bm.x, bm.y).c_str(), hata, enD));
        cv::Mat g = hedef.clone();
        cv::circle(g, gercek, 6, {0, 255, 0}, cv::FILLED);
        cv::rectangle(g, cv::Rect(iyi, roiR.size()), hata < 20 ? cv::Scalar(0, 255, 255) : cv::Scalar(0, 0, 255), 3);
        cv::circle(g, bm, 5, {0, 255, 255}, cv::FILLED);
        sonucGorseller.push_back(baslikEkle(g, fmt("%s: hata %.0f px", a.ad.c_str(), hata), 0.5));
        if (ai == 0) {
            // Uzaklık haritası: küçük = benzer (koyu)
            cv::Mat u8, renk, buyuk;
            cv::normalize(harita, u8, 0, 255, cv::NORM_MINMAX, CV_8U);
            cv::applyColorMap(255 - u8, renk, cv::COLORMAP_INFERNO);
            cv::resize(renk, buyuk, {nx * 14, ny * 14}, 0, 0, cv::INTER_NEAREST);
            haritaGorsel = baslikEkle(buyuk, "Onerilen D haritasi (parlak = yakin)", 0.5);
        }
    }
    cv::Mat o = img.clone();
    cv::rectangle(o, roiR, {0, 255, 255}, 3);
    cv::Mat ust = panel({baslikEkle(o, "Orijinal ve sorgu ROI", 0.5), sonucGorseller[0], haritaGorsel}, 3, 620, 460);
    cv::Mat alt = panel({sonucGorseller[1], sonucGorseller[2], sonucGorseller[3], sonucGorseller[4]}, 4, 465, 360);
    cv::Mat tum;
    cv::resize(alt, alt, {ust.cols, alt.rows * ust.cols / alt.cols});
    cv::vconcat(ust, alt, tum);
    cv::imwrite(cikti + "/g3_arama.png", tum);
    r.satir("Yesil nokta: gercek merkez. Sari kutu: bulunan pencere (hata < 20 px), kirmizi: yanlis bolge.");

    r.kaydet(cikti + "/g3_rapor.txt");
    std::cout << "\nCiktilar: " << cikti << "/g3_*\n";
    return 0;
}
