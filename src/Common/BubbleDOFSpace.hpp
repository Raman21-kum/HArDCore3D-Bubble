#ifndef BUBBLE_DOF_SPACE_HPP
#define BUBBLE_DOF_SPACE_HPP

#include <mesh.hpp>
#include <vsxgrad.hpp>
#include <basis.hpp>

#include <Eigen/Dense>

namespace HArDCore3D
{
  /*!
   * \addtogroup Common
   * @{
   */

  class BubbleDOFSpace  : public GlobalDOFSpace {
  public:

  typedef std::function<Eigen::Vector3d(const double &, const Eigen::Vector3d &)> FunctionType;  
     BubbleDOFSpace(
      const Mesh & mesh,
      const VSXGrad & vsx_G,
      size_t n_local_vertex_dofs,
      size_t  n_local_face_dofs,  
      bool  use_threads = true  
       );


 Eigen::MatrixXd cellgradient_correction(size_t iT ) const;

inline const Eigen::MatrixXd cellgradient_correction(const Cell & T) const
    {
      return cellgradient_correction(T.global_index());
    }

Eigen::MatrixXd cellsymgradient_correction(size_t iT) const;

inline const Eigen::MatrixXd cellsymgradient_correction(const Cell & T) const
    {
      return cellsymgradient_correction(T.global_index());
    }

// Eigen::MatrixXd compute_ddr_cell_averages(size_t iT) const;


Eigen::VectorXd interpolate_bubble(
          const FunctionType & q, 
          const double & lambda,         ///< The function to interpolate
          const int doe_face = -1         ///< Optional degree of face quadrature rules
          ) const;


/// Computes only the stabilisation matrix of the vertex
Eigen::MatrixXd computeStabilisation_vertex(
                                        const size_t iT,
                                        const IntegralWeight & weight =IntegralWeight(1.) 
                                        ) const;



 /// Computes only the stabilisation matrix of the face bubble
Eigen::MatrixXd computeStabilisation_correction(
                                     const size_t iT, ///< index of the cell
                                     const IntegralWeight & weight = IntegralWeight(1.) ///< weight function in the stabilisation, defaults to 1
                                     ) const;
                                    

Eigen::MatrixXd Bubble_CellPotential( const size_t iT ///< index of the cell 
                                      ) const;
/// Return the Bubble potential operator on cell T
    inline const Eigen::MatrixXd Bubble_CellPotential(const Cell & T) const
    {
      return Bubble_CellPotential(T.global_index());
    }



Eigen::MatrixXd Bubble_FacePotential( const size_t iF ///< index of the face 
                                      ) const;
/// Return the Bubble potential operator on cell T
    inline const Eigen::MatrixXd Bubble_FacePotential(const Face & F) const
    {
      return Bubble_FacePotential(F.global_index());
    }


std::vector<double> computeH1norms(
                          const std::vector<Eigen::VectorXd> & list_dofs, ///< The list of vectors representing the dofs                          
                          const std::string typegrad="full" ///< computes the norm using the "full" or "symmetric" gradient
                          ) const;
Eigen::MatrixXd cellSymGradient_full(size_t iT) const; 

 /// Return the Bubble symmetric gradient operator (expressed on Polyk3x3) on cell T
    inline const Eigen::MatrixXd cellSymGradient_full(const Cell & T) const
    {
      return cellSymGradient_full(T.global_index());
    }

Eigen::MatrixXd  Bubble_cellDivergence(size_t iT) const;

/// Return the Bubble divergence operator  on cell T
    inline const Eigen::MatrixXd Bubble_cellDivergence(const Cell & T) const
    {
      return Bubble_cellDivergence(T.global_index());
    }



Eigen::MatrixXd cellGradient_full(size_t iT) const;  

/// Return the Bubble symmetric gradient operator (expressed on Polyk3x3) on cell T
     inline const Eigen::MatrixXd cellGradient_full(const Cell & T) const
    {
      return cellGradient_full(T.global_index());
    }


Eigen::MatrixXd computeStabilisation_full(
                                        const size_t iT,
                                        const IntegralWeight & weight= IntegralWeight(1.)
                                        ) const;

    
Eigen::MatrixXd extract_gradient_matrix(const Eigen::MatrixXd& GT, int basis_index, size_t dim) const;

// Eigen::VectorXd compute_vertex_barycentric_weights(size_t iT) const;

// /// Return the barycentric_weights on cell T
//      inline const Eigen::VectorXd compute_vertex_barycentric_weights(const Cell & T) const
//     {
//       return compute_vertex_barycentric_weights(T.global_index());
//     }

  /// Return the mesh
    const Mesh & mesh() const
    {
      return m_mesh;
    }

    /// Returns the dimension of the local space on the face F (including edges and vertices)
    inline size_t dimensionFace(const Face & F) const
    {
      return F.n_vertices() * m_n_local_vertex_dofs + m_n_local_face_dofs;
    }
    
    /// Returns the dimension of the local space on the face of index iF (including edges and vertices)
    inline size_t dimensionFace(size_t iF) const
    {
      return dimensionFace(*m_mesh.face(iF));
    }

    /// Returns the dimension of the local space on the cell T (including faces, edges and vertices)
    inline size_t dimensionCell(const Cell & T) const
    {
      return T.n_vertices() * m_n_local_vertex_dofs + T.n_faces() * m_n_local_face_dofs;
    }
    
    /// Returns the dimension of the local space on the cell of index iT (including faces, edges and vertices)
    inline size_t dimensionCell(size_t iT) const
    {
      return dimensionCell(*m_mesh.cell(iT));
    }

private:
  const Mesh & m_mesh;
  const VSXGrad & m_vsxgrad;
  size_t m_n_local_vertex_dofs;
  size_t m_n_local_face_dofs;
  bool  m_use_threads;
  };

  //@}

} // namespace HArDCore3D

#endif // BUBBLE_DOF_SPACE_HPP


