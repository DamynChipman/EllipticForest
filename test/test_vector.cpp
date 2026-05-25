#include "gtest/gtest.h"
#include <EllipticForestApp.hpp>
#include <Vector.hpp>
#include <cmath>

using namespace EllipticForest;

TEST(Vector, init) {

    Vector<double> v1{};
    EXPECT_EQ(v1.size(), 0);

    Vector<double> v2(4);
    EXPECT_EQ(v2.size(), 4);
    EXPECT_EQ(v2.data().size(), 4);

    // double* d3 = (double*) malloc(4*sizeof(double));
    // d3[0] = 0; d3[1] = 10; d3[2] = 20; d3[3] = 30;
    // Vector<double> v3(4, d3);
    // EXPECT_EQ(v3.size(), 4);
    // EXPECT_EQ(v3.data().size(), 4);
    // // EXPECT_EQ(v3.data().data(), d3);
    // for (auto i = 0; i < 4; i++) {
    //     EXPECT_EQ(v3.data()[i], d3[i]);
    // }
    
    Vector<double> v4(4, 3.14);
    EXPECT_EQ(v4.size(), 4);
    for (auto i = 0; i < 4; i++) {
        EXPECT_EQ(v4[i], 3.14);
    }

    Vector<double> v5({0, 1, 2, 3});
    EXPECT_EQ(v5.size(), 4);
    EXPECT_EQ(v5.data().size(), 4);
    for (auto i = 0; i < 4; i++) {
        EXPECT_EQ(v5(i), (double) i);
    }

    Vector<double> v6(v5);
    EXPECT_EQ(v6.size(), v5.size());
    EXPECT_NE(&v6, &v5);
    for (auto i = 0; i < v6.size(); i++) {
        EXPECT_EQ(v6[i], v5[i]);
    }
    v6[1] = 10;
    EXPECT_NE(v6[1], v5[1]);

    Vector<double> v7 = v4;
    EXPECT_EQ(v7.size(), v4.size());
    EXPECT_NE(&v7, &v4);
    for (auto i = 0; i < v7.size(); i++) {
        EXPECT_EQ(v7[i], v4[i]);
    }
    v7[1] = 10;
    EXPECT_NE(v7[1], v4[1]);
    

}

TEST(Vector, range_returns_values) {

    Vector<int> v = {10, 20, 30, 40, 50};

    Vector<int> r1 = v.getRange(1, 3);
    Vector<int> r2 = v(2, 4);

    Vector<int> expected1 = {20, 30, 40};
    Vector<int> expected2 = {30, 40, 50};

    EXPECT_EQ(r1.size(), expected1.size());
    for (std::size_t i = 0; i < r1.size(); i++) {
        EXPECT_EQ(r1[i], expected1[i]);
    }

    EXPECT_EQ(r2.size(), expected2.size());
    for (std::size_t i = 0; i < r2.size(); i++) {
        EXPECT_EQ(r2[i], expected2[i]);
    }

}

TEST(Vector, segment_round_trip) {

    Vector<int> v = {1, 2, 3, 4, 5, 6};
    Vector<int> segment = v.getSegment(2, 3);
    Vector<int> expected_segment = {3, 4, 5};

    for (std::size_t i = 0; i < segment.size(); i++) {
        EXPECT_EQ(segment[i], expected_segment[i]);
    }

    Vector<int> replacement = {30, 40, 50};
    v.setSegment(2, replacement);

    Vector<int> expected = {1, 2, 30, 40, 50, 6};
    for (std::size_t i = 0; i < v.size(); i++) {
        EXPECT_EQ(v[i], expected[i]);
    }

}

TEST(Vector, index_set_validation) {

    Vector<double> v = {1.0, 2.0, 3.0};
    Vector<int> valid = {2, 0};
    Vector<double> selected = v(valid);

    EXPECT_EQ(selected.size(), 2);
    EXPECT_DOUBLE_EQ(selected[0], 3.0);
    EXPECT_DOUBLE_EQ(selected[1], 1.0);

    Vector<int> negative = {-1};
    Vector<int> too_large = {3};

    EXPECT_THROW(v(negative), std::out_of_range);
    EXPECT_THROW(v(too_large), std::out_of_range);

}

TEST(Vector, bounds_and_resize) {

    Vector<double> v = {1.0, 2.0, 3.0};

    EXPECT_NO_THROW(v[2]);
    EXPECT_THROW(v[3], std::out_of_range);
    EXPECT_THROW(v.getRange(2, 1), std::out_of_range);
    EXPECT_THROW(v.getSegment(2, 2), std::out_of_range);

    v.reserve(10);
    v.resize(5);
    EXPECT_EQ(v.size(), 5);
    EXPECT_EQ(v.data().size(), 5);
    v[4] = 9.0;
    EXPECT_DOUBLE_EQ(v[4], 9.0);

}

TEST(Vector, move_and_concatenate) {

    Vector<int> source = {1, 2, 3};
    Vector<int> moved(std::move(source));
    EXPECT_EQ(moved.size(), 3);
    EXPECT_EQ(moved[0], 1);
    EXPECT_EQ(moved[2], 3);

    Vector<int> combined = concatenate({Vector<int>({1, 2}), Vector<int>({3}), Vector<int>({4, 5})});
    Vector<int> expected = {1, 2, 3, 4, 5};

    EXPECT_EQ(combined.size(), expected.size());
    for (std::size_t i = 0; i < combined.size(); i++) {
        EXPECT_EQ(combined[i], expected[i]);
    }

}

TEST(Vector, elementwise_math_and_norms) {

    Vector<double> a = {1.0, 2.0, 3.0};
    Vector<double> b = {2.0, 4.0, 6.0};

    Vector<double> product = a * b;
    Vector<double> ratio = b / a;
    Vector<double> scaled = 3.0 * a;

    for (std::size_t i = 0; i < a.size(); i++) {
        EXPECT_DOUBLE_EQ(product[i], a[i] * b[i]);
        EXPECT_DOUBLE_EQ(ratio[i], b[i] / a[i]);
        EXPECT_DOUBLE_EQ(scaled[i], 3.0 * a[i]);
    }

    EXPECT_DOUBLE_EQ(vectorInfNorm(a, b), 3.0);
    EXPECT_NEAR(vectorL2Norm(a, b), std::sqrt(14.0), 1e-14);
    EXPECT_DOUBLE_EQ(a.dot(b), 28.0);

}
