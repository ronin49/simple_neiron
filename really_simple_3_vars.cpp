#include <iostream>
#include <cassert>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <format>
#include <iostream>

template <typename... Args>
void log(const std::string& fmt, Args&&... args) {
    std::cout << std::vformat(fmt, std::make_format_args(args...)) << '\n';
}

using Vector = std::vector<double>;
using Matrix = std::vector<std::vector<double>>;

double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double sigmoid_derivative(double y) {
    return y * (1.0 - y); // y = sigmoid(x)
}

double random_weight() {
    return ((double)std::rand() / RAND_MAX) * 2.0 - 1.0;
 //   log("random weight {}", res);
   // return res;
}

void print(const Vector& V, const std::string & m) {
	log("Vector {}", m);
    for (size_t i = 0; i < V.size(); ++i) {
            std::cout << " " << V[i];
    }
	std::cout << "\n";
}

void print(const Matrix& W, const std::string & m) {
	log("Matrix {}", m);
    for (size_t i = 0; i < W.size(); ++i) {
        for (size_t j = 0; j < W[0].size(); ++j)
            std::cout << " " << W[i][j];
	std::cout << "\n";
    }
}

Vector matvec(const Matrix& W, const Vector& x) {
    Vector result(W.size());
    for (size_t i = 0; i < W.size(); ++i) {
        result[i] = 0.0;
        for (size_t j = 0; j < x.size(); ++j)
            result[i] += W[i][j] * x[j];
    }
    return result;
}

Vector add(const Vector& a, const Vector& b) {
    Vector r(a.size());
    for (size_t i = 0; i < a.size(); ++i)
        r[i] = a[i] + b[i];
    return r;
}

Vector apply_sigmoid(const Vector& v) {
    Vector r(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        r[i] = sigmoid(v[i]);
    return r;
}

int main() {
    std::srand(42);

    // XOR dataset
    std::vector<Vector> X = {
	{0,0,0,0},
	{0,0,1,0},
	{0,1,0,0},
	{0,1,1,0},
	{1,0,0,0},
	{1,0,1,0},
	{1,1,0,0},
	{1,1,1,0}, 
    };
    std::vector<double> Y = {0, 0, 0, 0, 0, 0, 1, 0};

    // Weights and biases
    Matrix W1(1, Vector(4));
    Vector b1(1);

    for (auto& row : W1)
        for (auto& w : row) w = 0;
    for (auto& w : b1) w = 0;

    print(W1,"W1");
    print(b1,"b1");

    double lr = 0.5;

    int oper=1;
    for (int epoch = 0; epoch < 10000; ++epoch) {
        double loss = 0.0;

	int nochanges=0;
        for (size_t i = 0; i < X.size(); ++i) {
		if(oper == 20) assert(false);
            // ---- Forward pass ----
            Vector z1 = add(matvec(W1, X[i]), b1);
            //Vector a1 = apply_sigmoid(z1);
	    //print(a1, "a1");
	    auto delta = z1[0] - Y[i];
	    if(delta > 0.5) delta = 1;
	    else if(delta < -0.5) delta = -1;
	    if(Y[i]==0 && delta == -1 || delta == 0) delta =0;
	    if(delta==0)
	    nochanges++;


	    W1[0][0] -= X[i][0]*delta;
	    W1[0][1] -= X[i][1]*delta;
	    W1[0][2] -= X[i][2]*delta;
	    b1[0] -= delta;
    //print(X[i],"X[i]");
	    if(delta)
	    std::cout << ++oper << ":\t" << W1[0][0] << ' ' << W1[0][1] << ' ' << W1[0][2] << ' ' << b1[0] << std::endl;
    //print(b1,"b1");
        }
	if(nochanges==X.size())
	break;

    }

    // Test
    std::cout << "\nTesting:\n";
    for (size_t i = 0; i < X.size(); ++i) {
	    print(X[i],"X[i]");
        Vector a1 = add(matvec(W1, X[i]), b1);
        double y_hat = a1[0];
        std::cout << X[i][0] << " AND " << X[i][1]
                  << " = " << y_hat << "\n";
    }
    print(W1,"W1");
    print(b1,"b1");
}

