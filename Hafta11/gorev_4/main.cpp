// Görev 4 - SIFT (Scale-Invariant Feature Transform) öznitelikleri.
//
// cv::SIFT::create() ile (Lowe 2004):
//   1. Ölçek uzayı: görüntü farklı sigma'larla bulanıklaştırılır, ardışık
//      Gaussların farkı (DoG) alınır. DoG'nin uzay + ölçek ekstremumları
//      anahtar noktalardır. Düşük kontrastlı ve kenar üstündeki noktalar elenir.
//   2. Yön: noktanın çevresindeki gradyan yön histogramının tepesi.
//      Tanımlayıcı bu yöne göre hesaplandığı için döndürmeye karşı değişmezdir.
//   3. Tanımlayıcı: çevre 4x4 alt bölgeye ayrılır, her bölgede 8 selelik
//      yön histogramı: 4*4*8 = 128 boyutlu vektör.
//
// Çıktılar: sonuclar/g4_sift_noktalar.png, g4_sift_panel.png,
//           g4_sift_eslesme.png, g4_rapor.txt
#include "../ortak/oz_ortak.hpp"

using namespace oz;

// 128 boyutlu tanımlayıcıyı 4x4 hücre x 8 yön okları olarak çizer
cv::Mat tanimlayiciCiz(const float* d, int boyut = 480) {
    cv::Mat img(boyut, boyut, CV_8UC3, cv::Scalar(255, 255, 255));
    int h = boyut / 4;
    float mx = *std::max_element(d, d + 128) + 1e-9f;
    for (int i = 0; i <= 4; ++i) {
        cv::line(img, {i * h, 0}, {i * h, boyut}, {200, 200, 200}, 1);
        cv::line(img, {0, i * h}, {boyut, i * h}, {200, 200, 200}, 1);
    }
    for (int cy = 0; cy < 4; ++cy)
        for (int cx = 0; cx < 4; ++cx) {
            cv::Point m(cx * h + h / 2, cy * h + h / 2);
            for (int o = 0; o < 8; ++o) {
                double v = d[(cy * 4 + cx) * 8 + o] / mx;
                double t = o * PI / 4;
                cv::Point uc(m.x + static_cast<int>(0.45 * h * v * std::cos(t)),
                             m.y - static_cast<int>(0.45 * h * v * std::sin(t)));
                cv::arrowedLine(img, m, uc, {87, 53, 29}, 2, cv::LINE_AA, 0, 0.15);
            }
        }
    return img;
}

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;

    cv::Mat renkli = oku(veri + "/kahve.png");
    cv::Mat gri = okuGri(veri + "/kahve.png");

    auto sift = cv::SIFT::create();
    std::vector<cv::KeyPoint> kp;
    cv::Mat d;
    Sure t;
    sift->detectAndCompute(gri, cv::noArray(), kp, d);
    double ms = t.ms();
    std::vector<float> olcek;
    for (auto& k : kp) olcek.push_back(k.size);
    std::sort(olcek.begin(), olcek.end());
    r.satir(fmt("SIFT: %zu anahtar nokta, tanimlayici %dx%d float32, %.0f ms", kp.size(), d.rows, d.cols, ms));
    r.satir(fmt("nokta capi (olcek): min %.1f, medyan %.1f, max %.1f piksel", olcek.front(),
                olcek[olcek.size() / 2], olcek.back()));

    cv::Mat zengin;
    cv::drawKeypoints(renkli, kp, zengin, {0, 255, 0}, cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
    cv::imwrite(cikti + "/g4_sift_noktalar.png", zengin);

    std::vector<cv::KeyPoint> buyuk = kp;
    std::sort(buyuk.begin(), buyuk.end(), [](auto& a, auto& b) { return a.size > b.size; });
    buyuk.resize(std::min<size_t>(40, buyuk.size()));
    cv::Mat buyukImg;
    cv::drawKeypoints(renkli, buyuk, buyukImg, {0, 255, 255}, cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

    // Görselleştirme için yeterince büyük (çap >= 20) noktalar arasında en güçlüsü
    int idx = -1;
    for (int i = 0; i < static_cast<int>(kp.size()); ++i)
        if (kp[i].size >= 20 && (idx < 0 || kp[i].response > kp[idx].response)) idx = i;
    const cv::KeyPoint& k0 = kp[idx];
    r.satir(fmt("ornek nokta: konum (%.0f, %.0f), cap %.1f, yon %.0f derece, yanit %.3f", k0.pt.x, k0.pt.y, k0.size,
                k0.angle, k0.response));
    int yr = cvRound(k0.size);
    cv::Rect yama = cv::Rect(cvRound(k0.pt.x) - yr, cvRound(k0.pt.y) - yr, 2 * yr, 2 * yr) &
                    cv::Rect(0, 0, renkli.cols, renkli.rows);
    std::vector<double> vek(d.ptr<float>(idx), d.ptr<float>(idx) + 128);
    std::vector<std::string> bos(128, "");
    for (int i = 0; i < 128; i += 16) bos[i] = std::to_string(i);

    cv::imwrite(cikti + "/g4_sift_panel.png",
                panel({baslikEkle(zengin, fmt("SIFT: %zu nokta (daire = olcek, cizgi = baskin yon)", kp.size())),
                       baslikEkle(buyukImg, "en buyuk olcekli 40 nokta"),
                       baslikEkle(renkli(yama), fmt("ornek noktanin cevresi (cap %.0f, yon %.0f)", k0.size, k0.angle)),
                       baslikEkle(tanimlayiciCiz(d.ptr<float>(idx)), "tanimlayici: 4x4 hucre x 8 yon oku"),
                       cubukGrafik(bos, {vek}, {}, "ayni tanimlayici: 128 boyutlu vektor (her 8'li grup bir hucre)", 0,
                                   *std::max_element(vek.begin(), vek.end()), {700, 420})},
                      3, 620, 460));

    // Döndürme 45 + ölçek 1.4 ile eşleştirme
    auto don = donusumler(gri);
    const Donusum& dz = don[2];
    std::vector<cv::KeyPoint> kp2;
    cv::Mat d2;
    sift->detectAndCompute(dz.img, cv::noArray(), kp2, d2);
    auto es = eslestir(d, d2, cv::NORM_L2);
    int dogru = dogruEslesme(kp, kp2, es, dz.M);
    std::sort(es.begin(), es.end(), [](auto& a, auto& b) { return a.distance < b.distance; });
    if (es.size() > 80) es.resize(80);
    cv::Mat esImg;
    cv::drawMatches(gri, kp, dz.img, kp2, es, esImg, {0, 255, 0}, {0, 255, 0}, {},
                    cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
    cv::imwrite(cikti + "/g4_sift_eslesme.png", esImg);
    r.satir(fmt("\n%s: oran testinden gecen eslesmelerin %d tanesi dogru (en iyi 80 tanesi g4_sift_eslesme.png'de)",
                dz.ad.c_str(), dogru));

    saglamlikYaz(r, saglamlik(gri, sift, cv::NORM_L2, kp, d), kp.size());
    r.kaydet(cikti + "/g4_rapor.txt");
    return 0;
}
