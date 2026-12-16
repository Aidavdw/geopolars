//! Arguments that `geopolars/docs/source/reference/common_arguments.rst` documents,
//! named after their values, so that every argument with the same values shares one type.

const_enum!(
    pub enum ArgKeepNullEmpty {
        Null,
        Keep,
        Empty,
    }
);

const_enum!(
    pub enum ArgKeepNullErrorEmpty {
        Keep,
        Null,
        Error,
        Empty,
    }
);
