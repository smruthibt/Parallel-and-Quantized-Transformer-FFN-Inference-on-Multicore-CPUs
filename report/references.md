# References

One entry per line: `[@key] reference`. The sections cite with `[@key]` or `[@key1; @key2]`;
`scripts/build_report.py` numbers the entries in order of first citation, lists only cited ones, and
stops if a citation has no entry here.

[@radford2019] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever. Language models are unsupervised multitask learners. OpenAI technical report, 2019.
[@vaswani2017] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin. Attention is all you need. In *Advances in Neural Information Processing Systems 30* (NeurIPS), 2017.
[@jacob2018] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam and D. Kalenichenko. Quantization and training of neural networks for efficient integer-arithmetic-only inference. In *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition* (CVPR), pp. 2704-2713, 2018.
[@wu2020] H. Wu, P. Judd, X. Zhang, M. Isaev and P. Micikevicius. Integer quantization for deep learning inference: principles and empirical evaluation. arXiv:2004.09602, 2020.
[@dettmers2022] T. Dettmers, M. Lewis, Y. Belkada and L. Zettlemoyer. LLM.int8(): 8-bit matrix multiplication for transformers at scale. In *Advances in Neural Information Processing Systems 35* (NeurIPS), 2022.
[@xiao2023] G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth and S. Han. SmoothQuant: accurate and efficient post-training quantization for large language models. In *Proc. 40th International Conference on Machine Learning* (ICML), PMLR 202, 2023.
[@frantar2023] E. Frantar, S. Ashkboos, T. Hoefler and D. Alistarh. GPTQ: accurate post-training quantization for generative pre-trained transformers. In *Proc. International Conference on Learning Representations* (ICLR), 2023.
[@williams2009] S. Williams, A. Waterman and D. Patterson. Roofline: an insightful visual performance model for multicore architectures. *Communications of the ACM* 52(4), pp. 65-76, 2009.
[@mccalpin1995] J. D. McCalpin. Memory bandwidth and machine balance in current high performance computers. *IEEE Computer Society Technical Committee on Computer Architecture (TCCA) Newsletter*, pp. 19-25, December 1995.
[@openblas2012] Z. Xianyi, W. Qian and Z. Yunquan. Model-driven level 3 BLAS performance optimization on Loongson 3A processor. In *Proc. IEEE 18th International Conference on Parallel and Distributed Systems* (ICPADS), pp. 684-691, 2012. OpenBLAS: https://www.openblas.net
[@goto2008] K. Goto and R. A. van de Geijn. Anatomy of high-performance matrix multiplication. *ACM Transactions on Mathematical Software* 34(3), article 12, 2008.
[@merity2017] S. Merity, C. Xiong, J. Bradbury and R. Socher. Pointer sentinel mixture models. In *Proc. International Conference on Learning Representations* (ICLR), 2017.
[@hfperplexity] Hugging Face. Perplexity of fixed-length models. Transformers documentation, https://huggingface.co/docs/transformers/perplexity
[@hendrycks2016] D. Hendrycks and K. Gimpel. Gaussian error linear units (GELUs). arXiv:1606.08415, 2016.
[@moshier1989] S. L. Moshier. *Methods and Programs for Mathematical Functions*. Ellis Horwood, 1989 (the Cephes library).
[@intelsdm] Intel Corporation. *Intel 64 and IA-32 Architectures Software Developer's Manual*, volume 2 (instruction set reference: VPMADDUBSW, VPMADDWD, VPDPBUSD).
[@armarm] Arm Ltd. *Arm Architecture Reference Manual for A-profile architecture* (SDOT, SMMLA).
[@openmp] OpenMP Architecture Review Board. *OpenMP Application Programming Interface*, version 5.2, 2021.
[@kleen2005] A. Kleen. A NUMA API for Linux. Novell technical white paper, 2005 (libnuma and numactl).
[@wolf2020] T. Wolf, L. Debut, V. Sanh et al. Transformers: state-of-the-art natural language processing. In *Proc. 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations* (EMNLP), pp. 38-45, 2020.
[@paszke2019] A. Paszke, S. Gross, F. Massa et al. PyTorch: an imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32* (NeurIPS), 2019.
[@amdahl1967] G. M. Amdahl. Validity of the single processor approach to achieving large scale computing capabilities. In *Proc. AFIPS Spring Joint Computer Conference*, pp. 483-485, 1967.
