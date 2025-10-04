
#include <fstream>
#include <iostream>
#include "BubbleDOFSpace.hpp"
#include <basis.hpp>
#include <parallel_for.hpp>
#include <GMpoly_face.hpp>


using namespace HArDCore3D;

//------------------------------------------------------------------------------
// Constructors
//------------------------------------------------------------------------------

BubbleDOFSpace::BubbleDOFSpace(const Mesh & mesh, const VSXGrad & vsxgrad,
                 size_t n_local_vertex_dofs,
                 size_t  n_local_face_dofs,
                 bool  use_threads     
    )
  : GlobalDOFSpace(vsxgrad.mesh(), dimspace, 0, 1, 0),
    m_mesh(mesh),
    m_vsxgrad(vsxgrad),
    m_n_local_vertex_dofs(dimspace),
    m_n_local_face_dofs(1),
    m_use_threads(use_threads)    
{
  // Do nothing
}

Eigen::MatrixXd BubbleDOFSpace::cellgradient_correction(size_t iT) const
{
 const Cell & T = *mesh().cell(iT);
    size_t dim_Polyk3x3 = m_vsxgrad.cellBases(iT).Polyk3x3->dimension(); 
    Eigen::MatrixXd BGT_correction = Eigen::MatrixXd::Zero(dim_Polyk3x3, dimensionCell(T)); 
 for (size_t iF = 0; iF < T.n_faces(); iF++) {
    const Face & F = *T.face(iF);
    Eigen::Vector3d nF = F.normal();
     Eigen::VectorXd nKF = T.face_normal(T.index_face(&F));
    // T.face_orientation(iF) * F.normal();   
    Eigen::MatrixXd tensor_product_nF_nKF = nF * nKF.transpose();
    // Vectorized the matrix row-wise
    Eigen::VectorXd bubble_vectorized_row_mj = Eigen::Map<const Eigen::VectorXd>(tensor_product_nF_nKF.data(), dimspace*dimspace);
    double Scaling = F.measure()/T.measure();
    BGT_correction.col(localOffset(T, F)) +=  Scaling * bubble_vectorized_row_mj;
    // T.face_orientation(iF) *
  }
    return  BGT_correction;
}

Eigen::MatrixXd BubbleDOFSpace::cellsymgradient_correction(size_t iT) const
{
  // Simply symmetrize the gradient correction
  return m_vsxgrad.cellBases(iT).Polyk3x3->symmetriseOperator() * cellgradient_correction(iT);
}

// Eigen::MatrixXd BubbleDOFSpace::cellDivergence_correction(size_t iT) const
//     {
//       return m_vsxgrad.cellBases(iT).Polyk3x3->traceOperator() * cellgradient_correction(iT);
//     }
Eigen::MatrixXd BubbleDOFSpace:: cellSymGradient_full(size_t iT) const
{
const Cell & T = *mesh().cell(iT);
Eigen::MatrixXd GsT1 = cellsymgradient_correction(iT); 
size_t n_vertex_dofs =  T.n_vertices()*m_n_local_vertex_dofs;
Eigen::MatrixXd GsT2 = Eigen::MatrixXd::Zero(GsT1.rows(), dimensionCell(T));
GsT2.leftCols(n_vertex_dofs) = m_vsxgrad.cellSymGradient(iT);     
GsT2.rightCols(dimensionCell(T) - n_vertex_dofs) = GsT1.rightCols(dimensionCell(T) - n_vertex_dofs); 
return GsT2;
}

Eigen::MatrixXd BubbleDOFSpace::Bubble_cellDivergence(size_t iT) const
    {
      return m_vsxgrad.cellBases(iT).Polyk3x3->traceOperator() * cellSymGradient_full(iT);
    }

Eigen::MatrixXd BubbleDOFSpace::cellGradient_full(size_t iT) const 
{const Cell & T = *mesh().cell(iT);
Eigen::MatrixXd GsT1 = cellgradient_correction(iT); 
size_t n_vertex_dofs =  T.n_vertices()*m_n_local_vertex_dofs;
Eigen::MatrixXd GsT2 = Eigen::MatrixXd::Zero(GsT1.rows(), dimensionCell(T));
GsT2.leftCols(n_vertex_dofs) = m_vsxgrad.cellGradient(iT);      
GsT2.rightCols(dimensionCell(T) - n_vertex_dofs) = GsT1.rightCols(dimensionCell(T) - n_vertex_dofs); 
return GsT2;
}


Eigen::MatrixXd BubbleDOFSpace::Bubble_CellPotential(size_t iT) const
{ 
    const Cell & T = *mesh().cell(iT);
    
    size_t dim_P1 = m_vsxgrad.cellBases(iT).Polykpo3->dimension();
    MonomialCellIntegralsType int_mono_2_T = IntegrateCellMonomials(T, 2);
    
    
    Eigen::VectorXd x_bar_T = T.center_mass();
    
    QuadratureRule quad_T = generate_quadrature_rule(T, 2);
    auto basis_P1_quad = evaluate_quad<Function>::compute(*m_vsxgrad.cellBases(iT).Polykpo3, quad_T);
    
    Eigen::MatrixXd RhS = Eigen::MatrixXd::Zero(dim_P1, dimensionCell(T));
    
    //--------------------------------------------------------------------------
    // Build RHS: \int_{K} [GTv_D (x - \bar{x}_K) + \bar{v}_K]\cdot \phi_i dx
    //--------------------------------------------------------------------------
    
    size_t n_vertex_dofs = T.n_vertices() * dimspace;
    
    // Get VSXGrad's potential for vertex DOFs
    Eigen::MatrixXd vsx_cell_pot = m_vsxgrad.cellPotential(iT);
    
    for (size_t j = 0; j < dimensionCell(T); j++) {
        
        if (j < n_vertex_dofs) {
            //------------------------------------------------------------------
            // Vertex DOFs: use VSXGrad's potential directly
            //------------------------------------------------------------------
            RhS.col(j) = vsx_cell_pot.col(j);
            
        } else {
            //------------------------------------------------------------------
            // Face bubble DOFs: compute from gradient term
            //------------------------------------------------------------------
            Eigen::MatrixXd GT = cellGradient_full(iT);
            Eigen::MatrixXd grad_matrix = extract_gradient_matrix(GT, j, dimspace);
            
            for (size_t i = 0; i < dim_P1; i++) {
                double integral_value = 0.0;
                
                for (size_t iq = 0; iq < quad_T.size(); iq++) {
                    Eigen::VectorXd x = quad_T[iq].vector();
                    double weight = quad_T[iq].w;               
                    Eigen::VectorXd x_minus_xbar = x - x_bar_T;
                    Eigen::VectorXd grad_times_position = grad_matrix * x_minus_xbar;
                    Eigen::VectorXd phi_i = basis_P1_quad[i][iq];
                    integral_value += weight * grad_times_position.dot(phi_i);
                }            
                RhS(i, j) = integral_value;
            }
        }
    }
    
    //--------------------------------------------------------------------------
    // Solve: LHS * PT = RHS
    //--------------------------------------------------------------------------
    
    Eigen::MatrixXd LhS = GramMatrix(T, *m_vsxgrad.cellBases(iT).Polykpo3, int_mono_2_T);
    Eigen::MatrixXd cell_potential = LhS.partialPivLu().solve(RhS);
    
    return cell_potential;
}


Eigen::VectorXd BubbleDOFSpace::interpolate_bubble(const FunctionType & q, const double & lambda, const int doe_face) const
{
  // dimension of Interpolate_bubble
  Eigen::VectorXd qh = Eigen::VectorXd::Zero(dimension());
  // Set default quadrature degrees
  size_t dqr_face = (doe_face >= 0 ? doe_face : 3);
  // First calculate the Interpolate at vertices 
  std::function<void(size_t, size_t)> interpolate_vertices
    = [this, &qh, q, lambda](size_t start, size_t end) -> void
      {
        for (size_t iV = start; iV < end; iV++) {
          const Vertex & V = *mesh().vertex(iV);
          size_t offset_V = globalOffset(V);
          Eigen::Vector3d q_val = q(lambda, V.coords());          
          // Store the 3 components of the vector function at this vertex
          for (size_t comp = 0; comp < dimspace; comp++) {
            qh(offset_V + comp) = q_val(comp);
          }
        }
      };
  parallel_for(mesh().n_vertices(), interpolate_vertices, m_use_threads);

  // Interpolate at faces (bubble DOFs)
  std::function<void(size_t, size_t)> interpolate_faces
  = [this, &qh, q, lambda, dqr_face](size_t start, size_t end) -> void
    {
      for (size_t iF = start; iF < end; iF++) {
        const Face & F = *mesh().face(iF);  
    // first part
         MonomialScalarBasisFace scalar_basis = MonomialScalarBasisFace(F,0);
         QuadratureRule quad_F = generate_quadrature_rule(F, dqr_face);
         auto scalar_basis_quad_F = evaluate_quad<Function>::compute(scalar_basis, quad_F);
         Eigen::Vector3d nF = F.normal();        
        //  normal component a vector function with nF
         std::function<double(const Eigen::Vector3d &)> qnF = 
          [q, lambda, nF](const Eigen::Vector3d & x) -> double {
            return q(lambda, x).dot(nF);
          };
          double F_invsmes = 1.0 / F.measure(); 
          Eigen::VectorXd RhS = integrate(qnF, scalar_basis_quad_F, quad_F);
         // second part
          size_t F_glind = F.global_index();
          auto quad_P3F_F = evaluate_quad<Function>::compute(*m_vsxgrad.faceBases(F_glind).Polykpo3, quad_F);
          auto quad_PF_nF_F = scalar_product(quad_P3F_F, nF);
          // Extract coefficients of IU at vertices from qh
          Eigen::VectorXd qh_vert(dimspace*F.n_vertices());
                  size_t local_offset = 0;
          for (size_t iV = 0; iV < F.n_vertices(); iV++) {
              const Vertex & V = *F.vertex(iV);
              qh_vert.segment(local_offset, m_n_local_vertex_dofs) = 
              qh.segment(globalOffset(V), m_n_local_vertex_dofs);
              local_offset += m_n_local_vertex_dofs;
            }
              RhS -= compute_gram_matrix(scalar_basis_quad_F, quad_PF_nF_F, quad_F) * m_vsxgrad.facePotential(F)*qh_vert; 
             // qh.segment(globalOffset(F),numLocalDofsFace(F)) = F_invsmes * RhS;
              qh.segment(globalOffset(F), m_n_local_face_dofs) = F_invsmes * RhS;
          }
    };   
  parallel_for(mesh().n_faces(), interpolate_faces, m_use_threads); 
  return qh;
}  

Eigen::MatrixXd BubbleDOFSpace::computeStabilisation_vertex(
                                        const size_t iT,
                                        const IntegralWeight & weight
                                        ) const
{
  const Cell & T = *mesh().cell(iT); 
  
  Eigen::MatrixXd ST = Eigen::MatrixXd::Zero(dimensionCell(iT), dimensionCell(iT));
  Eigen::MatrixXd Potential_T = Bubble_CellPotential(T);
  
  // Vertex penalty: for each vertex, penalty on (u_V - P_T u(x_V))
  for (size_t iV = 0; iV < T.n_vertices(); iV++) {
    const Vertex & V = *T.vertex(iV);

// Evaluate basis functions at vertex V
  size_t nb_basis = m_vsxgrad.cellBases(iT).Polykpo3->dimension();
  Eigen::MatrixXd basis_at_V(3, nb_basis); // 3 x nb_basis matrix

for (size_t i = 0; i < nb_basis; i++) {
      // Each basis function returns a 3D vector
      Eigen::Vector3d phi_i_at_V = m_vsxgrad.cellBases(iT).Polykpo3->function(i, V.coords());
      basis_at_V.col(i) = phi_i_at_V;
    }
// Potential evaluated at vertex: (3 x dim_T) matrix
    Eigen::MatrixXd PT_at_V = basis_at_V * Potential_T;
// Identity matrix for vertex DOFs (3 x dim_T)
    Eigen::MatrixXd I_vertex = Eigen::MatrixXd::Zero(3, dimensionCell(iT));
    size_t offset = localOffset(T, V);
    I_vertex(0, offset + 0) = 1.0;
    I_vertex(1, offset + 1) = 1.0;
    I_vertex(2, offset + 2) = 1.0;
    
    // Difference matrix
    Eigen::MatrixXd delta = I_vertex - PT_at_V;
    // weight 
  double hTdm2 = std::pow(T.diam(), dimspace-2);
    // Add to stabilization: delta^T * delta
    ST += hTdm2 *  delta.transpose() * delta;
  }
  return ST;
}


Eigen::MatrixXd BubbleDOFSpace::computeStabilisation_correction(
                                        const size_t iT,
                                        const IntegralWeight & weight
                                        ) const
{
  const Cell & T = *mesh().cell(iT); 
  double hTdm2 = std::pow(T.diam(), dimspace-2);
  Eigen::MatrixXd ST = Eigen::MatrixXd::Zero(dimensionCell(T), dimensionCell(T));
  for (size_t iF = 0; iF < T.n_faces(); iF++){
  const Face & F = *T.face(iF);
   ST(localOffset(T, F), localOffset(T, F)) = hTdm2;   
 // ST(localOffset(T, F), localOffset(T, F)) = h_F;      
} // for iF
  return ST;
}

Eigen::MatrixXd BubbleDOFSpace::computeStabilisation_full(
                                        const size_t iT,
                                        const IntegralWeight & weight
                                        ) const
{
const Cell & T = *mesh().cell(iT);
size_t n_vertex_dofs =  T.n_vertices()*m_n_local_vertex_dofs;
Eigen::MatrixXd stab = computeStabilisation_correction(iT);
Eigen::MatrixXd stab_vert = computeStabilisation_vertex(iT);
// stab.block(0, 0, n_vertex_dofs, n_vertex_dofs) += m_vsxgrad.computeStabilisation(iT);
stab.block(0, 0, n_vertex_dofs, n_vertex_dofs) += stab_vert.block(0, 0, n_vertex_dofs, n_vertex_dofs);
return stab;
}

// Bubble face potential in BubbleDOFSpace
Eigen::MatrixXd BubbleDOFSpace::Bubble_FacePotential( const size_t iF) const
{
const Face F = *mesh().face(iF);
size_t n_Fvertex_dofs =  F.n_vertices()*m_n_local_vertex_dofs;
Eigen::MatrixXd vsx_facePt = m_vsxgrad.facePotential(F);
Eigen::MatrixXd Bubb_facePt = Eigen::MatrixXd::Zero(vsx_facePt.rows(), dimensionFace(F));
Bubb_facePt.leftCols(n_Fvertex_dofs) = vsx_facePt;
return Bubb_facePt;
}

std::vector<double> BubbleDOFSpace::computeH1norms(const std::vector<Eigen::VectorXd> & list_dofs, const std::string typegrad) const
{
  size_t nb_vectors = list_dofs.size();
  std::vector<Eigen::VectorXd> local_sqnorms(nb_vectors, Eigen::VectorXd::Zero(mesh().n_cells()));
  std::function<void(size_t, size_t)> compute_local_squarednorms
    = [this, &list_dofs, &local_sqnorms, &nb_vectors, &typegrad](size_t start, size_t end)->void
    {
      for (size_t iT = start; iT < end; iT++){
        Cell & T = *mesh().cell(iT);
        // Full or symmetric gradient
        Eigen::MatrixXd GT = Eigen::MatrixXd::Zero(m_vsxgrad.cellBases(iT).Polyk3x3->dimension(), dimensionCell(T));
        if (typegrad == "symmetric"){
          GT = cellSymGradient_full(iT);
        }else{
          GT = cellGradient_full(iT);
        }
        // Contribution of cell T
	     MonomialCellIntegralsType int_mono_2k = IntegrateCellMonomials(T, 0);
       Eigen::MatrixXd mass_Pk3x3_T = GramMatrix(T, *m_vsxgrad.cellBases(iT).Polyk3x3, int_mono_2k);
        Eigen::MatrixXd ST = computeStabilisation_full(iT);
    //   Eigen::MatrixXd ST = m_vsxgrad.computeStabilisation(iT);
       for (size_t i=0; i<nb_vectors; i++){
          Eigen::VectorXd uT = restrict(T, list_dofs[i]);
          local_sqnorms[i](iT) += uT.transpose() * (GT.transpose() * mass_Pk3x3_T * GT + ST) * uT;
        }        
      }
    };// dim_T × dim_T
  parallel_for(mesh().n_cells(), compute_local_squarednorms, true); 
  // Vector of outputs
  std::vector<double> list_norms(nb_vectors, 0.);
  for (size_t i=0; i<nb_vectors; i++){
    list_norms[i] = std::sqrt(std::abs(local_sqnorms[i].sum()));
  } 
  return list_norms;
}


// Extract gradient matrix from GT for a specific basis function
Eigen::MatrixXd BubbleDOFSpace::extract_gradient_matrix(const Eigen::MatrixXd& GT, int basis_index, size_t dim) const
{
    Eigen::MatrixXd grad_matrix = Eigen::MatrixXd::Zero(dim, dim);
    // Assuming GT stores gradients in a flattened form
       grad_matrix << GT(0, basis_index), GT(1, basis_index), GT(2, basis_index),
                      GT(3, basis_index), GT(4, basis_index), GT(5, basis_index),
                      GT(6, basis_index), GT(7, basis_index), GT(8, basis_index);
    
    return grad_matrix;
}


// Eigen::VectorXd BubbleDOFSpace::compute_vertex_barycentric_weights(size_t iT) const
// {
//   const Cell & T = *mesh().cell(iT);
//   size_t n_vertices = T.n_vertices();
//   Eigen::Vector3d xT = T.center_mass();
  
//   Eigen::VectorXd omega = Eigen::VectorXd::Zero(n_vertices);
  
//   // Decompose cell into tetrahedra: (xT, xF, x0, x1)
//   for (size_t iF = 0; iF < T.n_faces(); iF++){
//     const Face & F = *T.face(iF);
//     Eigen::Vector3d xF = F.center_mass();  
//     for (size_t iE = 0; iE < F.n_edges(); iE++){
//       const Edge & E = *F.edge(iE);     
//       Eigen::Vector3d x0 = E.vertex(0)->coords();
//       Eigen::Vector3d x1 = E.vertex(1)->coords();     
//       // Volume of tetrahedron
//       Eigen::Vector3d v1 = xF - xT;
//       Eigen::Vector3d v2 = x0 - xT;
//       Eigen::Vector3d v3 = x1 - xT;
//       double tet_volume = std::abs(v1.dot(v2.cross(v3))) / 6.0;     
//       // Get vertex indices 
//       size_t idx0 = T.index_vertex(E.vertex(0));
//       size_t idx1 = T.index_vertex(E.vertex(1));      
//       // Distribute volume to the two vertices
//       double vertex_share = tet_volume / 4.0;
//       omega(idx0) += vertex_share;
//       omega(idx1) += vertex_share;
//     }
//   } 
//   // Normalize
// double total_weight = omega.sum();
//   //if (total_weight > 1e-12) {
// //omega /= total_weight;
//  if (total_weight > 1e-12) {
//     omega /= total_weight;
//   } else {
//     // This should never happen for a valid mesh
//     std::cerr << "ERROR: Cell " << iT << " has zero total weight in barycentric computation!" << std::endl;
//    // omega = Eigen::VectorXd::Constant(n_vertices, 1.0 / n_vertices);
//   }

// // Eigen::Vector3d weighted_sum = Eigen::Vector3d::Zero();
// // for (size_t iV = 0; iV < n_vertices; iV++) {
// //   const Vertex & V = *T.vertex(iV);
// //   Eigen::Vector3d x_s = V.coords();  // Vertex coordinate
// //   weighted_sum += omega(iV) * x_s;  // Weighted sum
// // }
// // Eigen:: VectorXd diff = xT-weighted_sum;
// // std:: cout << "Difference of x_{T}- weight*x_{s}.sum() = " << diff << " and sum of weights is ="
// //  <<  omega.sum() <<  " and weights are = " << omega << std::endl;

// return omega;
// }


