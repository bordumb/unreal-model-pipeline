// Locate the visible posterior ear boundary independently of inner-fold
// landmarks. A depth discontinuity on the posed mesh gives the model edge.
struct Helix {
  double shift = 0, spread = 0;
  int accepted = 0;
  double rear = 0, top = 0, height = 0;
};
static Helix helix(const fs::path &home, const fs::path &out, const Camera &cam,
                   const cv::Mat &photo, const std::vector<cv::Point2f> &marks,
                   double px) {
  Person person(home, "models/heads", "side");
  SurfaceRaster screen(person, cam.size, &cam);
  cv::Mat display = photo.clone(), smooth;
  cv::GaussianBlur(photo, smooth, {}, .075 * px);
  int dir = cam.right[1] < 0 ? 1 : -1;
  auto box = cv::boundingRect(marks);
  std::vector<double> shifts;
  int rear = -cam.size.width;
  std::ofstream log(out / "helix.tsv");
  log << "row\tmodel\tphoto\tdepth_cm\tdrop\tdelta_px\n";
  for (int y = box.y + box.height / 10; y < box.y + .72 * box.height; ++y) {
    int limit = -cam.size.width * 2;
    for (const auto &m : marks)
      if (std::abs(m.y - y) < .18 * px)
        limit = std::max(limit, dir * cvRound(m.x));
    if (limit < -cam.size.width)
      continue;
    int model = -1, observed = -1;
    double jump = .18, gradient = 0;
    int span = std::max(1, cvRound(.12 * px));
    for (int j = cvRound(-.6 * px); j <= 1.75 * px; ++j) {
      int x = dir * (limit + j);
      if (x < span || x >= photo.cols - span)
        continue;
      int i = y * photo.cols + x;
      if (screen.face[i] >= 0 && screen.face[i + dir] >= 0) {
        double d = screen.depth[i + dir] - screen.depth[i];
        if (d > jump) {
          jump = d;
          model = x;
        }
      }
      if (j < .12 * px)
        continue;
      auto a = smooth.at<cv::Vec3b>(y, x - dir * span),
           b = smooth.at<cv::Vec3b>(y, x + dir * span);
      double g = int(a[2]) - b[2] + .5 * (int(a[1]) - b[1]);
      if (g > gradient) {
        gradient = g;
        observed = x;
      }
    }
    if (model < 0 || observed < 0 || gradient < 14 ||
        std::abs(observed - model) > 1.5 * px)
      continue;
    log << y << '\t' << model << '\t' << observed << '\t' << jump << '\t'
        << gradient << '\t' << observed - model << '\n';
    shifts.push_back(observed - model);
    rear = std::max(rear, dir * model);
    display.at<cv::Vec3b>(y, model) = {20, 120, 255};
    display.at<cv::Vec3b>(y, observed) = {255, 255, 20};
  }
  int pad = cvRound(2 * px);
  auto crop = (box + cv::Size(2 * pad, 2 * pad) - cv::Point(pad, pad)) &
              cv::Rect({}, photo.size());
  cv::imwrite((out / "helix.png").string(), display(crop));
  if (shifts.size() < std::max(12., .22 * box.height))
    throw std::runtime_error("insufficient visible posterior ear contour");
  std::sort(shifts.begin(), shifts.end());
  double med = shifts[shifts.size() / 2];
  for (auto &v : shifts)
    v = std::abs(v - med);
  std::sort(shifts.begin(), shifts.end());
  std::cout << "posterior ear rows " << shifts.size() << " median shift " << med
            << " px, MAD " << shifts[shifts.size() / 2] << " px, px/cm " << px
            << '\n';
  return {med,
          shifts[shifts.size() / 2],
          int(shifts.size()),
          double(dir * rear),
          double(box.y),
          double(box.height)};
}
