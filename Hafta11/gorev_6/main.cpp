// Görev 6 - FAST, BRIEF, ORB, HOG, SIFT, LBP ve renk histogramının karşılaştırılması.
//
// Araştırma raporu README.md içindedir. Bu program rapordaki iddiaları aynı
// görüntü ve aynı bozulmalar üzerinde ölçer.
//
// Yerel (anahtar nokta) yöntemler: FAST, FAST + BRIEF (kendi gerçeklememiz), ORB, SIFT
//   - süre, nokta sayısı, tanımlayıcı boyutu
//   - FAST sadece dedektördür. Onun için "tekrar bulunabilirlik" ölçülür:
//     orijinal noktaların yüzde kaçı bozulmuş görüntüde 4 px içinde yeniden bulunuyor.
//   - tanımlayıcılı yöntemlerde: oran testinden sonra doğru eşleşme sayısı
//
// Global yöntemler: HOG, uniform LBP histogramı, renk histogramı (HSV H-S ve BGR)
//   - orijinal ile bozulmuş görüntünün vektör benzerliği (kosinüs)
//   - aynı ölçü orijinal ile tamamen farklı bir görüntü (kedi) arasında
//     (ayırt edicilik için taban değer)
//
// Çıktılar: sonuclar/g6_tablo_yerel.md, g6_tablo_global.md, g6_grafik.png, g6_rapor.txt
#include "../ortak/oz_ortak.hpp"

using namespace oz;

// FAST tekrar bulunabilirliği (%)
double fastTekrar(cv::Ptr<cv::FastFeatureDetector> fast, const cv::Mat& img, const Donusum& d, double tol = 4.0) {
    std::vector<cv::KeyPoint> k1, k2;
    fast->detect(img, k1);
    fast->detect(d.img, k2);
    if (k2.empty()) return 0;
    // İkinci görüntünün noktalarını ızgaraya koy: en yakın komşu araması hızlı olsun
    const int H = 8;
    int gw = img.cols / H + 1, gh = img.rows / H + 1;
    std::vector<std::vector<cv::Point2f>> izgara(static_cast<size_t>(gw) * gh);
    for (auto& k : k2)
        izgara[static_cast<size_t>(std::clamp(int(k.pt.y) / H, 0, gh - 1)) * gw + std::clamp(int(k.pt.x) / H, 0, gw - 1)]
            .push_back(k.pt);
    int icinde = 0, bulunan = 0;
    for (auto& k : k1) {
        const cv::Mat& M = d.M;
        double x = M.at<double>(0, 0) * k.pt.x + M.at<double>(0, 1) * k.pt.y + M.at<double>(0, 2);
        double y = M.at<double>(1, 0) * k.pt.x + M.at<double>(1, 1) * k.pt.y + M.at<double>(1, 2);
        if (x < 0 || y < 0 || x >= img.cols || y >= img.rows) continue;
        ++icinde;
        int gx = int(x) / H, gy = int(y) / H;
        bool var = false;
        for (int yy = gy - 1; yy <= gy + 1 && !var; ++yy)
            for (int xx = gx - 1; xx <= gx + 1 && !var; ++xx) {
                if (xx < 0 || yy < 0 || xx >= gw || yy >= gh) continue;
                for (auto& p : izgara[static_cast<size_t>(yy) * gw + xx])
                    if (std::hypot(p.x - x, p.y - y) < tol) { var = true; break; }
            }
        bulunan += var;
    }
    return 100.0 * bulunan / std::max(icinde, 1);
}

// ---------------------------------------------------------------------------
// Global tanımlayıcılar
// ---------------------------------------------------------------------------
std::vector<double> vHog(const cv::Mat& img) {
    cv::Mat g, k;
    cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
    cv::resize(g, k, {256, 256}, 0, 0, cv::INTER_AREA);
    return hogHesapla(k, 16).vektor;
}

std::vector<double> vLbp(const cv::Mat& img) {
    cv::Mat g;
    cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
    return histogram(lbpUniform(g, 8, 1), 10);
}

std::vector<double> histVektor(const cv::Mat& h) {
    std::vector<double> v(h.begin<float>(), h.end<float>());
    double t = 0;
    for (double e : v) t += e;
    for (double& e : v) e /= t;
    return v;
}

std::vector<double> vRenkHsv(const cv::Mat& img) {   // HSV, H (30 sele) x S (32 sele)
    cv::Mat hsv, h;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    int kanal[] = {0, 1}, boy[] = {30, 32};
    float hr[] = {0, 180}, sr[] = {0, 256};
    const float* aralik[] = {hr, sr};
    cv::calcHist(&hsv, 1, kanal, cv::Mat(), h, 2, boy, aralik);
    return histVektor(h);
}

std::vector<double> vRenkBgr(const cv::Mat& img) {   // BGR 8x8x8
    cv::Mat h;
    int kanal[] = {0, 1, 2}, boy[] = {8, 8, 8};
    float a[] = {0, 256};
    const float* aralik[] = {a, a, a};
    cv::calcHist(&img, 1, kanal, cv::Mat(), h, 3, boy, aralik);
    return histVektor(h);
}

// Global tanımlayıcılar bütün görüntüye baktığı için warpAffine'in eklediği
// siyah kenarlar sonucu bozar (0.6 ölçekte görüntünün %64'ü siyah olur).
// Burada siyah dolgu eklemeyen dönüşümler kullanılır.
std::vector<std::pair<std::string, cv::Mat>> globalBozulmalar(const cv::Mat& img) {
    std::vector<std::pair<std::string, cv::Mat>> b;
    cv::Mat m;
    cv::rotate(img, m, cv::ROTATE_90_CLOCKWISE);
    b.push_back({"dondurme 90", m.clone()});
    cv::warpAffine(img, m, cv::getRotationMatrix2D({img.cols / 2.f, img.rows / 2.f}, 30, 1), img.size(),
                   cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
    b.push_back({"dondurme 30 (yansitmali kenar)", m.clone()});
    cv::resize(img, m, {}, 0.5, 0.5, cv::INTER_AREA);
    b.push_back({"olcek 0.5", m.clone()});
    b.push_back({"kirpma (ortadaki %70)",
                 img(cv::Rect(int(img.cols * .15), int(img.rows * .15), int(img.cols * .7), int(img.rows * .7))).clone()});
    for (auto& d : donusumler(img))
        if (d.ad.rfind("parlaklik", 0) == 0 || d.ad.rfind("Gauss", 0) == 0) b.push_back({d.ad, d.img});
    std::vector<cv::Mat> k;
    cv::split(img, k);
    std::swap(k[0], k[2]);
    cv::merge(k, m);
    b.push_back({"renk degisimi (R ve B takas)", m.clone()});
    return b;
}

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;

    cv::Mat renkli = oku(veri + "/kahve.png");
    cv::Mat gri = okuGri(veri + "/kahve.png");
    auto bozulmalar = donusumler(gri);

    // ---------------- Yerel yöntemler ----------------
    std::vector<std::string> yb;
    for (auto& d : bozulmalar) yb.push_back(d.ad);
    std::string md = "| Yontem | Sure (ms) | Nokta | Tanimlayici |";
    for (auto& a : yb) md += " " + a + " |";
    md += "\n|---|---|---|---|";
    for (size_t i = 0; i < yb.size(); ++i) md += "---|";
    md += "\n";

    auto fast = cv::FastFeatureDetector::create(20);
    std::vector<cv::KeyPoint> kpf;
    Sure tf;
    for (int i = 0; i < 10; ++i) fast->detect(gri, kpf);
    md += fmt("| FAST | %.1f | %zu | yok (sadece dedektor) |", tf.ms() / 10, kpf.size());
    for (auto& d : bozulmalar) md += fmt(" %%%.0f tekrar |", fastTekrar(fast, gri, d));
    md += "\n";

    struct Yerel {
        std::string ad;
        cv::Ptr<cv::Feature2D> f;
        int norm;
    };
    std::vector<Yerel> yerel = {{"FAST + BRIEF", cv::makePtr<Brief>(20, 1000), cv::NORM_HAMMING},
                                {"ORB", cv::ORB::create(1000), cv::NORM_HAMMING},
                                {"SIFT", cv::SIFT::create(), cv::NORM_L2}};
    std::vector<std::vector<double>> oranlar;
    for (auto& y : yerel) {
        std::vector<cv::KeyPoint> kp;
        cv::Mat d;
        Sure t;
        for (int i = 0; i < 3; ++i) y.f->detectAndCompute(gri, cv::noArray(), kp, d);
        double ms = t.ms() / 3;
        std::string boyut = d.depth() == CV_8U ? fmt("%d bayt = %d bit", d.cols, d.cols * 8)
                                               : fmt("%d x float32 = %d bayt", d.cols, d.cols * 4);
        md += fmt("| %s | %.1f | %zu | %s |", y.ad.c_str(), ms, kp.size(), boyut.c_str());
        std::vector<double> oran;
        for (auto& s : saglamlik(gri, y.f, y.norm, kp, d)) {
            md += fmt(" %d |", s.dogru);
            oran.push_back(100.0 * s.dogru / kp.size());
        }
        md += "\n";
        oranlar.push_back(oran);
    }
    std::ofstream(cikti + "/g6_tablo_yerel.md") << md;
    r.satir("Yerel yontemler (hucreler: dogru eslesme sayisi; FAST icin tekrar bulunabilirlik):");
    r.satir(md);

    // ---------------- Global yöntemler ----------------
    cv::Mat kedi = oku(veri + "/kedi.png");
    cv::resize(kedi, kedi, renkli.size());
    auto gb = globalBozulmalar(renkli);
    struct Global {
        std::string ad;
        std::vector<double> (*f)(const cv::Mat&);
    };
    std::vector<Global> global = {{"HOG", vHog},
                                  {"LBP (uniform hist.)", vLbp},
                                  {"Renk hist. (HSV H-S)", vRenkHsv},
                                  {"Renk hist. (BGR 8x8x8)", vRenkBgr}};
    std::string gmd = "| Yontem | Sure (ms) | Boyut |";
    for (auto& b : gb) gmd += " " + b.first + " |";
    gmd += " **farkli goruntu (kedi)** |\n|---|---|---|";
    for (size_t i = 0; i <= gb.size(); ++i) gmd += "---|";
    gmd += "\n";
    std::vector<std::vector<double>> olcekli;
    for (auto& g : global) {
        Sure t;
        auto v0 = g.f(renkli);
        double ms = t.ms();
        double taban = kosinus(v0, g.f(kedi));
        gmd += fmt("| %s | %.1f | %zu |", g.ad.c_str(), ms, v0.size());
        std::vector<double> o;
        for (auto& b : gb) {
            double k = kosinus(v0, g.f(b.second));
            gmd += fmt(" %.3f |", k);
            o.push_back((k - taban) / (1 - taban));
        }
        gmd += fmt(" **%.3f** |\n", taban);
        olcekli.push_back(o);
    }
    std::ofstream(cikti + "/g6_tablo_global.md") << gmd;
    r.satir("Global yontemler (kosinus benzerligi, 1 = ayni). Bir bozulmaya dayanikli olmak icin deger, "
            "kedi sutunundaki taban degerden belirgin yuksek olmali:");
    r.satir(gmd);

    // ---------------- Grafik ----------------
    std::vector<std::string> gad;
    for (auto& b : gb) gad.push_back(b.first);
    cv::Mat g1 = cubukGrafik(yb, oranlar, {"FAST + BRIEF", "ORB", "SIFT"},
                             "Yerel: bozulmadan sonra dogru eslesen nokta orani (%)", 0, 75, {900, 520}, true);
    cv::Mat g2 = cubukGrafik(gad, olcekli, {"HOG", "LBP (uniform)", "Renk HSV H-S", "Renk BGR 8x8x8"},
                             "Global: 1 = degismez, 0 ve alti = farkli goruntu kadar uzak", -0.6, 1.05, {900, 520},
                             true);
    cv::Mat g;
    cv::hconcat(g1, g2, g);
    cv::imwrite(cikti + "/g6_grafik.png", g);

    r.kaydet(cikti + "/g6_rapor.txt");
    return 0;
}
