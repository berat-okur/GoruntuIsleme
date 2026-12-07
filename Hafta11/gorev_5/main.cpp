// Görev 5 - ORB (Oriented FAST and Rotated BRIEF) öznitelikleri.
//
// cv::ORB::create() ile (Rublee ve ark. 2011):
//   1. FAST köşe dedektörü: çevredeki 16 pikselden en az 9 ardışık olanı
//      merkezden belirgin parlak ya da koyuysa köşe. 8 seviyeli görüntü
//      piramidinde (1.2 kat) çalıştırılarak ölçek bilgisi elde edilir.
//   2. Harris yanıtına göre en iyi N nokta seçilir.
//   3. Yön: yama içindeki yoğunluk ağırlık merkezinin (intensity centroid) açısı.
//   4. rBRIEF tanımlayıcısı: yama bu yöne göre döndürülür, 256 piksel çifti
//      karşılaştırılır (p < q ise 1): 256 bit = 32 bayt.
//      Eşleştirme Hamming uzaklığıyla yapılır (XOR + bit sayma). Bu çok hızlıdır.
//
// Çıktılar: sonuclar/g5_orb_noktalar.png, g5_orb_panel.png,
//           g5_orb_eslesme.png, g5_rapor.txt
#include "../ortak/oz_ortak.hpp"

using namespace oz;

int main(int argc, char** argv) {
    std::string veri = argVeya(argc, argv, 1, "veri");
    std::string cikti = argVeya(argc, argv, 2, "sonuclar");
    klasorHazirla(cikti);
    Rapor r;

    cv::Mat renkli = oku(veri + "/kahve.png");
    cv::Mat gri = okuGri(veri + "/kahve.png");

    auto orb = cv::ORB::create(1000);
    std::vector<cv::KeyPoint> kp;
    cv::Mat d;
    Sure t;
    orb->detectAndCompute(gri, cv::noArray(), kp, d);
    double ms = t.ms();
    r.satir(fmt("ORB: %zu anahtar nokta, tanimlayici %dx%d uint8 (= 256 bit), %.1f ms", kp.size(), d.rows, d.cols, ms));
    std::vector<int> seviye(8, 0);
    for (auto& k : kp) ++seviye[k.octave];
    std::string sv;
    for (int v : seviye) sv += fmt("%d ", v);
    r.satir("piramit seviyelerine gore nokta sayisi: " + sv);

    cv::Mat zengin, sade, guclu;
    cv::drawKeypoints(renkli, kp, zengin, {0, 255, 0}, cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);
    cv::imwrite(cikti + "/g5_orb_noktalar.png", zengin);
    cv::drawKeypoints(renkli, kp, sade, {0, 255, 0});
    // Panelde okunur olsun diye en güçlü 120 nokta zengin çizilir
    std::vector<cv::KeyPoint> ilk = kp;
    std::sort(ilk.begin(), ilk.end(), [](auto& a, auto& b) { return a.response > b.response; });
    ilk.resize(std::min<size_t>(120, ilk.size()));
    cv::drawKeypoints(renkli, ilk, guclu, {0, 255, 0}, cv::DrawMatchesFlags::DRAW_RICH_KEYPOINTS);

    int idx = 0;
    for (int i = 1; i < static_cast<int>(kp.size()); ++i)
        if (kp[i].response > kp[idx].response) idx = i;
    const cv::KeyPoint& k0 = kp[idx];
    cv::Mat bitler(16, 16, CV_8U);
    int birler = 0;
    for (int b = 0; b < 256; ++b) {
        int bit = (d.at<uchar>(idx, b / 8) >> (7 - b % 8)) & 1;
        bitler.at<uchar>(b / 16, b % 16) = bit ? 0 : 255;   // siyah = 1
        birler += bit;
    }
    r.satir(fmt("ornek nokta: konum (%.0f, %.0f), cap %.0f, yon %.0f derece, piramit seviyesi %d, "
                "1 olan bit sayisi %d/256", k0.pt.x, k0.pt.y, k0.size, k0.angle, k0.octave, birler));
    cv::Mat bitBuyuk;
    cv::resize(bitler, bitBuyuk, {384, 384}, 0, 0, cv::INTER_NEAREST);
    int yr = cvRound(k0.size / 2);
    cv::Rect yama = cv::Rect(cvRound(k0.pt.x) - yr, cvRound(k0.pt.y) - yr, 2 * yr, 2 * yr) &
                    cv::Rect(0, 0, renkli.cols, renkli.rows);

    // Hamming uzaklığı dağılımı: doğru eşleşmeler (30 derece döndürme) vs rastgele çiftler
    auto don = donusumler(gri);
    std::vector<cv::KeyPoint> kp2;
    cv::Mat d2;
    orb->detectAndCompute(don[0].img, cv::noArray(), kp2, d2);
    auto es = eslestir(d, d2, cv::NORM_HAMMING);
    std::vector<double> hDogru(64, 0), hRast(64, 0);
    std::vector<double> dogruUz, rastUz;
    for (auto& m : es)
        if (dogruEslesme(kp, kp2, {m}, don[0].M) == 1) dogruUz.push_back(m.distance);
    cv::RNG rng(0);
    for (int i = 0; i < 3000; ++i)
        rastUz.push_back(cv::norm(d.row(rng.uniform(0, d.rows)), d2.row(rng.uniform(0, d2.rows)), cv::NORM_HAMMING));
    for (double v : dogruUz) hDogru[std::min(63, static_cast<int>(v) / 4)] += 1;
    for (double v : rastUz) hRast[std::min(63, static_cast<int>(v) / 4)] += 1;
    auto medyan = [](std::vector<double> v) {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    r.satir(fmt("Hamming uzakligi medyani: dogru eslesmeler %.0f, rastgele ciftler %.0f (256 bit uzerinden)",
                medyan(dogruUz), medyan(rastUz)));
    std::vector<std::string> et(64, "");
    for (int i = 0; i < 64; i += 8) et[i] = std::to_string(i * 4);
    double ust = std::max(*std::max_element(hDogru.begin(), hDogru.end()), *std::max_element(hRast.begin(), hRast.end()));

    cv::imwrite(cikti + "/g5_orb_panel.png",
                panel({baslikEkle(guclu, "ORB: en guclu 120 nokta (daire = piramit olcegi, cizgi = yon)"),
                       baslikEkle(sade, fmt("butun %zu noktanin konumu", kp.size())),
                       baslikEkle(renkli(yama), fmt("ornek noktanin yamasi (yon %.0f)", k0.angle)),
                       baslikEkle(bitBuyuk, "tanimlayici: 256 bit (16x16), siyah = 1"),
                       cubukGrafik(et, {hRast, hDogru}, {"rastgele ciftler", "dogru eslesmeler (30 derece)"},
                                   "Hamming uzakligi dagilimi", 0, ust, {700, 420})},
                      3, 620, 460));

    // Döndürme 45 + ölçek 1.4 ile eşleştirme
    const Donusum& dz = don[2];
    orb->detectAndCompute(dz.img, cv::noArray(), kp2, d2);
    es = eslestir(d, d2, cv::NORM_HAMMING);
    int dogru = dogruEslesme(kp, kp2, es, dz.M);
    std::sort(es.begin(), es.end(), [](auto& a, auto& b) { return a.distance < b.distance; });
    if (es.size() > 80) es.resize(80);
    cv::Mat esImg;
    cv::drawMatches(gri, kp, dz.img, kp2, es, esImg, {0, 255, 0}, {0, 255, 0}, {},
                    cv::DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);
    cv::imwrite(cikti + "/g5_orb_eslesme.png", esImg);
    r.satir(fmt("\n%s: oran testinden gecen eslesmelerin %d tanesi dogru", dz.ad.c_str(), dogru));

    saglamlikYaz(r, saglamlik(gri, orb, cv::NORM_HAMMING, kp, d), kp.size());
    r.kaydet(cikti + "/g5_rapor.txt");
    return 0;
}
