// Author: Jerome Droniou

#include <iostream>
#include <fstream>
#include <iomanip>

#include <boost/math/constants/constants.hpp>

#include <boost/program_options.hpp>
#include <boost/timer/timer.hpp>

#include <mesh.hpp>
#include <mesh_builder.hpp>
#include <GMpoly_cell.hpp>

#include <parallel_for.hpp>
#include <max_degrees_quadratures.hpp>

#include "Bubble-test.hpp"

#include "vsxgrad-test.hpp"
#include "BubbleDOFSpace.hpp"

#define FORMAT(W)                                                       \
  std::setiosflags(std::ios_base::left) << std::setw(W) << std::setfill(' ')

using namespace HArDCore3D;

//------------------------------------------------------------------------------
// Mesh filenames
//------------------------------------------------------------------------------

const std::string mesh_dir = "../meshes/";
std::string default_mesh = mesh_dir + "Voro-small-0/RF_fmt/voro-2";

//------------------------------------------------------------------------------

int main(int argc, const char* argv[])
{
  // Program options
  boost::program_options::options_description desc("Allowed options");
  desc.add_options()
    ("help,h", "Display this help message")
    ("mesh,m", boost::program_options::value<std::string>(), "Set the mesh")
    ("degree,k", boost::program_options::value<size_t>()->default_value(0), "The polynomial degree of the sequence")
    ("pthread,p", boost::program_options::value<bool>()->default_value(true), "Use thread-based parallelism")
    ("function,f", boost::program_options::value<int>()->default_value(2), "Select the function to interpolate");

  boost::program_options::variables_map vm;
  boost::program_options::store(boost::program_options::parse_command_line(argc, argv, desc), vm);
  boost::program_options::notify(vm);

  // Display the help options
  if (vm.count("help")) {
    std::cout << desc << std::endl;
    return 0;
  }

  // Select the mesh
  std::string mesh_file = (vm.count("mesh") ? vm["mesh"].as<std::string>() : default_mesh);

  std::cout << FORMAT(25) << "[main] Mesh file" << mesh_file << std::endl;
  
  // Select the degree
  size_t K = vm["degree"].as<size_t>();

  std::cout << FORMAT(25) << "[main] Degree" << K << std::endl;
  
  // Build the mesh
  MeshBuilder meshbuilder = MeshBuilder(mesh_file);
  std::unique_ptr<Mesh> mesh_ptr = meshbuilder.build_the_mesh();

  // Create DDR core
  bool use_threads = (vm.count("pthread") ? vm["pthread"].as<bool>() : true);
  std::cout << "[main] " << (use_threads ? "Parallel execution" : "Sequential execution") << std:: endl;
  DDRCore ddr_core(*mesh_ptr, K, use_threads);

  // Create SXGrad and VSXGrad
  SerendipityProblem sp(ddr_core, use_threads, std::cout, false);
  VSXGrad vsx_grad(sp);
  BubbleDOFSpace Bubb_sp(ddr_core.mesh(), vsx_grad, dimspace, 1, use_threads);

  // Select and interpolate a scalar function
  int function_to_interpolate = (vm.count("function") ? vm["function"].as<int>() : 0);  

  // Functions for bubble interpolation (with lambda parameter)
  BubbleDOFSpace::FunctionType q;
  std::function<Eigen::Matrix3d(const double &, const Eigen::Vector3d&)> grad_q;

  switch (function_to_interpolate) {
  case 0:
    std::cout << "[main] Interpolating trigonometric function" << std::endl;
    q = trigonometric_bubble;
    grad_q = grad_trigonometric_bubble;
    break;

  case 1:
    std::cout << "[main] Interpolating constant function" << std::endl;
    q = constant_bubble;
    grad_q = grad_constant_bubble;
    break;
    
  case 2:
    std::cout << "[main] Interpolating linear function" << std::endl;
    q = linear_bubble;
    grad_q = grad_linear_bubble;
    break;
    
  case 3:
    std::cout << "[main] Interpolating quadratic function" << std::endl;
    q = quadratic_bubble;
    grad_q = grad_quadratic_bubble;
    break;

  default:
    std::cerr << "ERROR: Unknown function" << std::endl;
    exit(1);
  }

  double lambda = 1;
  auto qh = Bubb_sp.interpolate_bubble(q, lambda, MAX_DOE_FACE);
  // std::cout << "Size of uI1: " << qh.size() << std::endl;
  
  //------------------------------------------------------------------------------  
  // Faces

  Eigen::VectorXd PF_errors_faces = Eigen::VectorXd::Zero(mesh_ptr->n_faces());

  auto compute_errors_faces
    = [&mesh_ptr, &vsx_grad, &Bubb_sp, &qh, &PF_errors_faces, q, lambda](size_t start, size_t end)
      {
	      for (size_t iF = start; iF < end; iF++) {
	        const Face & F = *mesh_ptr->face(iF);
          // Eigen::MatrixXd PF = Bubb_sp.Bubble_FacePotential(F);
          // Eigen::MatrixXd PF1 = vsx_grad.facePotential(F);
          // std::cout << "Size of PF: " << PF.size() << " and  " << "size of PF1 "  <<  PF1.size() << std::endl;
          // std::cout << "Rows of PF: " << PF.rows() << " and  " << "Rows of PF1 "  <<  PF1.rows() << std::endl;
          //  std::cout << "Cols of PF: " << PF.cols() << " and  " << "Cols of PF1 "  <<  PF1.cols() << std::endl;
     
	        QuadratureRule quad_2kp2_F = generate_quadrature_rule(F, 2 * (vsx_grad.degree() + 1));

	        Eigen::VectorXd IF_q = Bubb_sp.restrictFace(iF, qh);

	        Eigen::MatrixXd PF_IF_q = Bubb_sp.Bubble_FacePotential(F) * IF_q;
	        auto PF_basis_quad = evaluate_quad<Function>::compute(*vsx_grad.faceBases(iF).Polykpo3, quad_2kp2_F);

	        PF_errors_faces(iF) = squared_l2_error(q, lambda, PF_IF_q, PF_basis_quad, quad_2kp2_F);
	      } // for iF
      };

  std::cout << "[main] Checking the approximation properties of the face potential" << std::endl;
  parallel_for(mesh_ptr->n_faces(), compute_errors_faces, use_threads);

  double PF_error = std::sqrt( PF_errors_faces.sum() );
  std::cout << FORMAT(25) << "[main] L2-error for the potential at faces " << std::scientific << PF_error << std::endl;

//   //------------------------------------------------------------------------------
//   // Cells
  
  Eigen::VectorXd GT_errors_cells = Eigen::VectorXd::Zero(mesh_ptr->n_cells());
  Eigen::VectorXd GsT_errors_cells = Eigen::VectorXd::Zero(mesh_ptr->n_cells());
  Eigen::VectorXd PT_errors_cells = Eigen::VectorXd::Zero(mesh_ptr->n_cells());
  Eigen::VectorXd DT_errors_cells = Eigen::VectorXd::Zero(mesh_ptr->n_cells());  
  Eigen::VectorXd ST_errors_cells = Eigen::VectorXd::Zero(mesh_ptr->n_cells());  
  Eigen::VectorXd H1norm_cells = Eigen::VectorXd::Zero(mesh_ptr->n_cells());  
  Eigen::VectorXd symH1norm_cells = Eigen::VectorXd::Zero(mesh_ptr->n_cells());
  
// Symmetric gradient function with lambda parameter
     std::function<MatrixRd(const double &, const VectorRd &)> sym_grad_q 
        = [grad_q](const double & lambda, const VectorRd & x)->MatrixRd { 
             return symmetrise_matrix(grad_q(lambda, x)); 
         };
  
   auto compute_errors_cells
     = [&mesh_ptr, &vsx_grad, &Bubb_sp, &qh, &GT_errors_cells, &GsT_errors_cells,  &PT_errors_cells, &ST_errors_cells, &DT_errors_cells,
      &H1norm_cells, &symH1norm_cells, q, grad_q, sym_grad_q, lambda](size_t start, size_t end)
      {
	      for (size_t iT = start; iT < end; iT++) {
	        const Cell & T = *mesh_ptr->cell(iT);

	        QuadratureRule quad_2kpo_T = generate_quadrature_rule(T, 2 * (vsx_grad.degree()+1));

	        Eigen::VectorXd IT_q = Bubb_sp.restrictCell(iT, qh);
	        
	        Eigen::MatrixXd GT_IT_q = Bubb_sp.cellGradient_full(iT) * IT_q;
	        auto GT_basis_quad = evaluate_quad<Function>::compute(*vsx_grad.cellBases(iT).Polyk3x3, quad_2kpo_T);
	        GT_errors_cells(iT) = squared_l2_error(grad_q, lambda, GT_IT_q, GT_basis_quad, quad_2kpo_T);
	        
	        Eigen::MatrixXd GsT_IT_q = Bubb_sp.cellSymGradient_full(iT) * IT_q;
	        GsT_errors_cells(iT) = squared_l2_error(sym_grad_q, lambda, GsT_IT_q, GT_basis_quad, quad_2kpo_T);

 	        Eigen::VectorXd PT_IT_q = Bubb_sp.Bubble_CellPotential(iT) * IT_q;
 	        auto PT_basis_quad = evaluate_quad<Function>::compute(*vsx_grad.cellBases(iT).Polykpo3, quad_2kpo_T);
 	        PT_errors_cells(iT) = squared_l2_error(q, lambda, PT_IT_q, PT_basis_quad, quad_2kpo_T);
	                  
          std::function<double(const double &, const VectorRd &)> div_q = 
            [grad_q](const double & lambda, const VectorRd & x)->double
              { return grad_q(lambda, x).trace(); };
              
          auto scalarPk_basis_quad = evaluate_quad<Function>::compute(*vsx_grad.sXgrad().cellBases(iT).Polyk, quad_2kpo_T);
 	        Eigen::VectorXd DT_IT_q = Bubb_sp.Bubble_cellDivergence(iT) * IT_q;
	        DT_errors_cells(iT) = squared_l2_error(div_q, lambda, DT_IT_q, scalarPk_basis_quad, quad_2kpo_T);
          
  	       // Eigen::MatrixXd ST = vsx_grad.computeStabilisation(iT);
           Eigen::MatrixXd ST =Bubb_sp.computeStabilisation_full(iT);
           ST_errors_cells(iT) = std::abs(IT_q.transpose() * ST * IT_q);

          // error on norms: compute int_T (grad q)^2, int_T (sym grad q)^2
          double int_gradq2 = 0.;
          double int_symgradq2 = 0.;
          for (size_t iqn=0; iqn < quad_2kpo_T.size(); iqn++){
            int_gradq2 += quad_2kpo_T[iqn].w * grad_q(lambda, quad_2kpo_T[iqn].vector()).squaredNorm();
            int_symgradq2 += quad_2kpo_T[iqn].w * sym_grad_q(lambda, quad_2kpo_T[iqn].vector()).squaredNorm();
          }
          H1norm_cells(iT) = std::abs(int_gradq2);
          symH1norm_cells(iT) = std::abs(int_symgradq2);
          
	      } // for iT
      };
 
   std::cout << "[main] Checking the approximation properties of the cell gradient" << std::endl;
   parallel_for(mesh_ptr->n_cells(), compute_errors_cells, use_threads);

   double GT_error = std::sqrt( GT_errors_cells.sum() );
   double GsT_error = std::sqrt( GsT_errors_cells.sum() );
   double PT_error = std::sqrt( PT_errors_cells.sum() );
   double DT_error = std::sqrt( DT_errors_cells.sum() );
   double ST_error = std::sqrt( ST_errors_cells.sum() );
   double H1norm_error = std::abs( H1norm_cells.sum() - std::pow(vsx_grad.computeH1norms(std::vector<Eigen::VectorXd> {qh})[0], 2));
   double symH1norm_error = std::abs( symH1norm_cells.sum() - std::pow(vsx_grad.computeH1norms(std::vector<Eigen::VectorXd> {qh}, "symmetric")[0], 2));

   std::cout << FORMAT(25) << "[main] L2-error for the gradient at cells " << std::scientific << GT_error << std::endl;
   std::cout << FORMAT(25) << "[main] L2-error for the symmetric gradient at cells " << std::scientific << GsT_error << std::endl;
   std::cout << FORMAT(25) << "[main] L2-error for the potential at cells " << std::scientific << PT_error << std::endl;
   std::cout << FORMAT(25) << "[main] L2-error for the divergence at cells  " << std::scientific << DT_error << std::endl;  
   std::cout << FORMAT(25) << "[main] Stabilisation error  " << std::scientific << ST_error << std::endl;  
   std::cout << FORMAT(25) << "[main] H1-error " << std::scientific << H1norm_error << std::endl;  
   std::cout << FORMAT(25) << "[main] symmetric H1-error " << std::scientific << symH1norm_error << std::endl;  
   
// Error of vertex values
   double error_vertices = 0.;
  std::vector<VectorRd> q_vertices = vsx_grad.computeVertexValues(qh);
   for (size_t iV=0; iV < mesh_ptr->n_vertices(); iV++){
     error_vertices += (q_vertices[iV] - q(lambda, mesh_ptr->vertex(iV)->coords())).norm();
   }
   error_vertices /= mesh_ptr->n_vertices();
   std::cout << FORMAT(25) << "[main] Error vertex values " << std::scientific << error_vertices << std::endl;  
   std::cout << "[main] Mesh size: " << mesh_ptr->h_max() << std::endl;
   std::cout << "[main] Done" << std::endl;
   exit(0);
 }