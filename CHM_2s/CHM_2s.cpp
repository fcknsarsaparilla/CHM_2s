#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <algorithm>

using namespace std;

const double EPS1 = 1e-9;
const double EPS2 = 1e-9;
const int MAX_ITER = 100;

void F(const vector<double>& x, vector<double>& f) {
    f[0] = x[0] * x[0] * x[1] * x[1] - 3 * x[0] * x[0] - 6 * x[1] * x[1] * x[1] + 8;
    f[1] = x[0] * x[0] * x[0] * x[0] - 9 * x[1] + 2;
}

void JacobianAnalytic(const vector<double>& x, vector<double>& J)
{
    double x0 = x[0];
    double x1 = x[1];

    J[0] = 2 * x0 * x1 * x1 - 6 * x0;
    J[1] = 2 * x0 * x0 * x1 - 18 * x1 * x1;
    J[2] = 4 * x0 * x0 * x0;
    J[3] = -9.0;

}

void JacobianNumeric(const vector<double>& x, vector<double>& J, double M = 0.01)
{
    int n = x.size();
    J.assign(n * n, 0.0);
    vector<double> xp = x, xm = x;
    vector<double> fp(n), fm(n);
    double h;

    for (int j = 0; j < n; ++j) {
        h = M * fabs(x[j]);
        if (h < 1e-14) h = 1e-14;

        double saved = x[j];
        xp[j] = saved + h;
        xm[j] = saved - h;

        F(xp, fp);
        F(xm, fm);

        xp[j] = xm[j] = saved;

        for (int i = 0; i < n; ++i)
            J[i * n + j] = (fp[i] - fm[i]) / (2.0 * h);
    }
}

bool Gauss(vector<double>& A, vector<double>& b, vector<double>& x, int n)
{
    vector<int> IOR(n);          
    for (int k = 0; k < n; ++k)
        IOR[k] = k;

    for (int k = 0; k < n; ++k)
    {
        int max_row = k;
        double max_val = fabs(A[IOR[k] * n + k]);

        for (int i = k + 1; i < n; ++i)
        {
            double val = fabs(A[IOR[i] * n + k]);
            if (val > max_val)
            {
                max_val = val;
                max_row = i;
            }
        }

        swap(IOR[k], IOR[max_row]);

        if (max_val < 1e-15)
            return false;  
        int pk = IOR[k];  
        for (int i = k + 1; i < n; ++i)
        {
            int pi = IOR[i];
            double coef = A[pi * n + k] / A[pk * n + k];
            for (int j = k; j < n; ++j)
                A[pi * n + j] -= coef * A[pk * n + j];

            b[pi] -= coef * b[pk]; 
        }
    }

    x.assign(n, 0.0);
    for (int i = n - 1; i >= 0; --i)
    {
        int pi = IOR[i];
        double sum = 0.0;
        for (int j = i + 1; j < n; ++j)
            sum += A[pi * n + j] * x[j];

        x[i] = (b[pi] - sum) / A[pi * n + i];
    }

    return true;
}

void NewtonMethod(bool use_numeric = false, double M = 0.01)
{
    int n = 2; 
    vector<double> x(n);

    x[0] = -1.5;
    x[1] = 1.5;


    cout << "\n=== Метод Ньютона ";
    if (use_numeric) cout << "(численный Якобиан, M=" << M << ") ===\n";
    else cout << "(аналитический Якобиан) ===\n";

    cout << "k\t    x1\t\t\t   x2\t\t  delta1\t  delta2\n";
    cout << "0\t" << x[0] << "\t " << x[1] << "\t\t---\t\t---\n";

    int iter = 0;

    while (iter < MAX_ITER)
    {
        iter++;
        vector<double> f(n);
        F(x, f);

        double delta1 = 0.0;
        for (double val : f) delta1 = max(delta1, abs(val));

        vector<double> J(n * n);
        if (use_numeric)
            JacobianNumeric(x, J, M);
        else
            JacobianAnalytic(x, J);

        vector<double> minusF (n);
        for (int i = 0; i < n; ++i)
            minusF [i] = -f[i];

        vector<double> dx(n);
        if (!Gauss(J, minusF, dx, n)) {
            cout << "Ошибка: матрица J вырожденная!\n";
            return;
        }

        vector<double> x_new = x;
        double delta2 = 0.0;
        for (int i = 0; i < n; ++i) {
            x_new[i] += dx[i];
            double d = abs(dx[i]);
            delta2 = max(delta2, d);
        }

        cout << iter << "\t" << x_new[0] << "\t" << x_new[1]
            << "\t\t" << delta1 << "\t\t " << delta2 << fixed << "\n";

        if (delta1 <= EPS1 && delta2 <= EPS2) {
            cout << "\nРешение найдено за " << iter << " итераций!\n";
            cout << "x1 = " << x_new[0] << "\n";
            cout << "x2 = " << x_new[1] << "\n";
            cout << "Невязка = " << delta1 << "\n";
            break;
        }

        x = x_new;

        if (iter == MAX_ITER)
            cout << "Превышено максимальное число итераций!\n";
    }
}

int main()
{
    setlocale(LC_ALL, "Russian");

    NewtonMethod(false);

    NewtonMethod(true, 0.01);
    NewtonMethod(true, 0.05);
    NewtonMethod(true, 0.10);

    return 0;
}