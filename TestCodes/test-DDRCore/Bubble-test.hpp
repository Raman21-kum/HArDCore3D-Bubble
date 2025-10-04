#ifndef VSXGRAD_TEST_HPP
#define VSXGRAD_TEST_HPP

#include <boost/math/constants/constants.hpp>
#include <vsxgrad.hpp>
#include <BubbleDOFSpace.hpp>

namespace HArDCore3D
{
  
  static const double PI = boost::math::constants::pi<double>();
  using std::sin;

  //------------------------------------------------------------------------------
  
  static VSXGrad::FunctionType
  trigonometric = [](const VectorRd & x) -> VectorRd {
			   return sin(PI * x(0)) * sin(PI * x(1)) * sin(PI * x(2)) * VectorRd(1., 1., 1.)
			            + (std::pow(x(0),3) + x(1)*x(2)) * VectorRd(0., 2., 1.);
			 };
  
  static std::function<MatrixRd(const Eigen::Vector3d&)>
  grad_trigonometric = [](const Eigen::Vector3d & x) -> MatrixRd {
			  MatrixRd G = MatrixRd::Zero();
        G.row(0) << PI * Eigen::Vector3d(
							    cos(PI * x(0)) * sin(PI * x(1)) * sin(PI * x(2)),
							    sin(PI * x(0)) * cos(PI * x(1)) * sin(PI * x(2)),
							    sin(PI * x(0)) * sin(PI * x(1)) * cos(PI * x(2))
							    ).transpose();
        G.row(1) << PI * Eigen::Vector3d(
							    cos(PI * x(0)) * sin(PI * x(1)) * sin(PI * x(2)),
							    sin(PI * x(0)) * cos(PI * x(1)) * sin(PI * x(2)),
							    sin(PI * x(0)) * sin(PI * x(1)) * cos(PI * x(2))
							    ).transpose()
							    + 2 * VectorRd(3*std::pow(x(0),2), x(2), x(1) ).transpose();
        G.row(2) << PI * Eigen::Vector3d(
							    cos(PI * x(0)) * sin(PI * x(1)) * sin(PI * x(2)),
							    sin(PI * x(0)) * cos(PI * x(1)) * sin(PI * x(2)),
							    sin(PI * x(0)) * sin(PI * x(1)) * cos(PI * x(2))
							    ).transpose()
									+ VectorRd(3*std::pow(x(0),2), x(2), x(1) ).transpose();

				return G;
			      };
  //------------------------------------------------------------------------------

  static std::function<VectorRd(const VectorRd&)>
  constant = [](const VectorRd & x) -> VectorRd {
		      return VectorRd(1., 1., 1.);
		    };

  static std::function<MatrixRd(const VectorRd&)>
  grad_constant = [](const VectorRd & x) -> MatrixRd {
			   return MatrixRd::Zero();
			 };

  //------------------------------------------------------------------------------

  static std::function<VectorRd(const VectorRd&)>
  linear = [](const VectorRd & x) -> VectorRd {
		    return (1. + x(0) + 2. * x(1) + 3. * x(2)) * VectorRd(-1., 1., 0.);
		  };

  static std::function<MatrixRd(const Eigen::Vector3d&)>
  grad_linear = [](const Eigen::Vector3d & x) -> MatrixRd {
       MatrixRd G = MatrixRd::Zero();
       G.row(0) << -VectorRd(1., 2., 3.).transpose();
       G.row(1) << VectorRd(1., 2., 3.).transpose();
       return G;
		       };

  //------------------------------------------------------------------------------
  
  static std::function<VectorRd(const VectorRd&)>
  quadratic = [](const VectorRd & x) -> VectorRd {
		       return linear(x) + (std::pow(x(0), 2) + 2. * std::pow(x(1), 2) + 3. * std::pow(x(2), 2)) * VectorRd(-1., 0., 5.);
		     };

  static std::function<MatrixRd(const Eigen::Vector3d&)>
  grad_quadratic = [](const Eigen::Vector3d & x) -> MatrixRd {
        MatrixRd G = grad_linear(x);
        G.row(0) += -1 * VectorRd(2*x(0), 4*x(1), 6*x(2)).transpose();
        G.row(2) += 5 * VectorRd(2*x(0), 4*x(1), 6*x(2)).transpose();       
		    return G; 
			  };

  //------------------------------------------------------------------------------

//------------------------------------------------------------------------------
  // Wrapper functions for BubbleDOFSpace (requires lambda parameter)
  //------------------------------------------------------------------------------

  static BubbleDOFSpace::FunctionType
  trigonometric_bubble = [](const double & lambda, const VectorRd & x) -> VectorRd {
    return trigonometric(x);
  };

  static BubbleDOFSpace::FunctionType
  constant_bubble = [](const double & lambda, const VectorRd & x) -> VectorRd {
    return constant(x);
  };

  static BubbleDOFSpace::FunctionType
  linear_bubble = [](const double & lambda, const VectorRd & x) -> VectorRd {
    return linear(x);
  };

  static BubbleDOFSpace::FunctionType
  quadratic_bubble = [](const double & lambda, const VectorRd & x) -> VectorRd {
    return quadratic(x);
  };

//------------------------------------------------------------------------------
// Gradient wrapper functions for BubbleDOFSpace (requires lambda parameter)
//------------------------------------------------------------------------------

static std::function<MatrixRd(const double &, const Eigen::Vector3d&)>
grad_trigonometric_bubble = [](const double & lambda, const Eigen::Vector3d & x) -> MatrixRd {
  return grad_trigonometric(x);
};

static std::function<MatrixRd(const double &, const Eigen::Vector3d&)>
grad_constant_bubble = [](const double & lambda, const Eigen::Vector3d & x) -> MatrixRd {
  return grad_constant(x);
};

static std::function<MatrixRd(const double &, const Eigen::Vector3d&)>
grad_linear_bubble = [](const double & lambda, const Eigen::Vector3d & x) -> MatrixRd {
  return grad_linear(x);
};

static std::function<MatrixRd(const double &, const Eigen::Vector3d&)>
grad_quadratic_bubble = [](const double & lambda, const Eigen::Vector3d & x) -> MatrixRd {
  return grad_quadratic(x);
};


  // template<typename T>
  // double squared_l2_error(
	// 		  const std::function<T(const double &, const Eigen::Vector3d&)> & f,
	// 		  const Eigen::VectorXd & fX,
	// 		  const boost::multi_array<T, 2> & fX_basis_quad,
	// 		  const QuadratureRule & quad_X
	// 		  )
  // {
  //   // Check that the dimensions are consistent
  //   assert(
	//    fX_basis_quad.shape()[0] == (size_t)fX.size() &&
	//    fX_basis_quad.shape()[1] == quad_X.size()
	//    );
    
  //   double err = 0.;

  //   for (size_t iqn = 0; iqn < quad_X.size(); iqn++) {
  //     T f_iqn = f(quad_X[iqn].vector());
      
  //     T fX_iqn = fX(0) * fX_basis_quad[0][iqn];
  //     for (size_t i = 1; i < fX_basis_quad.shape()[0]; i++) {
	//       fX_iqn += fX(i) * fX_basis_quad[i][iqn];
  //     } // for i

  //     T diff_iqn = f_iqn - fX_iqn;

  //     err += quad_X[iqn].w * scalar_product(diff_iqn, diff_iqn);
  //   } // for iqn

  //   return err;
  // }
		       
   template<typename T>
double squared_l2_error(
    const std::function<T(const double &, const Eigen::Vector3d&)> & f,
    const double & lambda, 
    const Eigen::VectorXd & fX,
    const boost::multi_array<T, 2> & fX_basis_quad,
    const QuadratureRule & quad_X
)
{
  // Check that the dimensions are consistent
  assert(
    fX_basis_quad.shape()[0] == (size_t)fX.size() &&
    fX_basis_quad.shape()[1] == quad_X.size()
  );
  
  double err = 0.;

  for (size_t iqn = 0; iqn < quad_X.size(); iqn++) {
    T f_iqn = f(lambda, quad_X[iqn].vector()); 
    
    T fX_iqn = fX(0) * fX_basis_quad[0][iqn];
    for (size_t i = 1; i < fX_basis_quad.shape()[0]; i++) {
      fX_iqn += fX(i) * fX_basis_quad[i][iqn];
    } // for i

    T diff_iqn = f_iqn - fX_iqn;

    err += quad_X[iqn].w * scalar_product(diff_iqn, diff_iqn);
  } // for iqn

  return err;
}

} // end of namespace HArDCore3D

#endif