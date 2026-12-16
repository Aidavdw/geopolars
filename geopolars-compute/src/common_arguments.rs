//! Arguments that `geopolars/docs/source/reference/common_arguments.rst` documents,
//! named after their values, so that every argument with the same values shares one type.

const_enum!(
    /// What a kernel does with a linestring or ring that an operation left too short.
    /// Implements `short_lines`.
    pub enum ArgKeepNullEmpty {
        Null,
        Keep,
        Empty,
    }
);

const_enum!(
    /// What a kernel does with a polygon it makes with an empty exterior but a hole with vertices.
    /// Implements `empty_polygon_exterior`.
    #[derive(Default)]
    pub enum ArgKeepNullErrorEmpty {
        Keep,
        #[default]
        Null,
        Error,
        Empty,
    }
);
